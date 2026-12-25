//! Fan, temperature and thermal-pressure readings (macOS, unprivileged, std FFI only).
//!
//! - Fans and temperatures come from the AppleSMC user client (IOKit): `IOConnectCallStructMethod` selector 2 with
//!   the 80-byte `SMCKeyData` struct. The key list is enumerated once per process (about 3000 keys, under a second)
//!   and the chosen keys' info cached, so a later `read` is one call per key (about 0.1 ms each, ~25 ms in all).
//! - On M5 Ultra every fan and temperature key is `flt ` (a little-endian f32). `Tg*` (168 keys) are the GPU die
//!   sensors: they rise ~10 °C from idle to a busy GPU; `Tp*` (48) the CPU's. Readings outside 5–150 °C are
//!   sentinels (-113.2, 0.0) and are dropped.
//! - Thermal pressure is the `com.apple.system.thermalpressurelevel` notify state (0 nominal … 4 sleeping).

use std::ffi::{CString, c_char, c_void};
use std::sync::Mutex;

use crate::rows::ResourceRow;

/// One reading. Fields are empty / None when unread.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Thermal {
    /// Each fan's actual speed (`F<i>Ac`, RPM).
    pub fans_rpm: Vec<f64>,
    /// Each fan's minimum speed (`F<i>Mn`, RPM): the floor the fan idles at.
    pub fans_min_rpm: Vec<f64>,
    /// Each fan's maximum speed (`F<i>Mx`, RPM).
    pub fans_max_rpm: Vec<f64>,
    /// The GPU die temperature (°C): the max over the `Tg*` sensors.
    pub temp_c: Option<f64>,
    /// The mean over the `Tg*` sensors (°C).
    pub temp_gpu_mean_c: Option<f64>,
    /// The CPU die temperature (°C): the max over the `Tp*` sensors.
    pub temp_cpu_c: Option<f64>,
    /// `nominal` / `moderate` / `heavy` / `trapping` / `sleeping`.
    pub pressure: Option<&'static str>,
}

/// Read fans, temperatures and thermal pressure. Never fails: what cannot be read stays empty (and is logged once).
pub fn read() -> Thermal {
    static SENSORS: Mutex<Option<Sensors>> = Mutex::new(None);
    static WARNED: std::sync::Once = std::sync::Once::new();
    let mut t = Thermal {
        pressure: pressure(),
        ..Default::default()
    };
    let mut guard = SENSORS.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        match Sensors::open() {
            Ok(s) => *guard = Some(s),
            Err(e) => {
                WARNED.call_once(|| tracing::warn!("leo-obs: no fan/temperature readings: {e}"))
            }
        }
    }
    if let Some(s) = guard.as_ref() {
        s.fill(&mut t);
    }
    t
}

/// Fill a `resources` row's fan and thermal columns.
pub fn fill(row: &mut ResourceRow) {
    let t = read();
    row.fan_rpm = t.fans_rpm.iter().copied().reduce(f64::max);
    row.fan_rpm_min = t.fans_rpm.iter().copied().reduce(f64::min);
    row.temp_c = t.temp_c;
    row.thermal_pressure = t.pressure.unwrap_or_default().to_string();
}

/// The thermal pressure level's name; None when unreadable.
pub fn pressure() -> Option<&'static str> {
    let name = CString::new("com.apple.system.thermalpressurelevel").ok()?;
    let mut token = 0;
    let mut state = 0u64;
    // SAFETY: plain libSystem notify calls with valid pointers; the token is cancelled before returning.
    unsafe {
        if notify_register_check(name.as_ptr(), &mut token) != 0 {
            return None;
        }
        let status = notify_get_state(token, &mut state);
        notify_cancel(token);
        if status != 0 {
            return None;
        }
    }
    pressure_name(state)
}

fn pressure_name(level: u64) -> Option<&'static str> {
    ["nominal", "moderate", "heavy", "trapping", "sleeping"]
        .get(usize::try_from(level).ok()?)
        .copied()
}

/// The SMC connection and the keys chosen at enumeration.
struct Sensors {
    smc: Smc,
    fans: u32,
    gpu: Vec<u32>,
    cpu: Vec<u32>,
}

impl Sensors {
    fn open() -> Result<Sensors, String> {
        let smc = Smc::open()?;
        let fans = smc.read_value(fourcc(b"FNum"))? as u32;
        let count = smc.read_value(fourcc(b"#KEY"))? as u32;
        let (mut gpu, mut cpu) = (Vec::new(), Vec::new());
        for i in 0..count {
            let Ok(key) = smc.key_at(i) else { continue };
            let group = match &key.to_be_bytes()[..2] {
                b"Tg" => &mut gpu,
                b"Tp" => &mut cpu,
                _ => continue,
            };
            if smc.is_flt(key) {
                group.push(key);
            }
        }
        if gpu.is_empty() {
            return Err(format!("no Tg* temperature keys among {count} SMC keys"));
        }
        Ok(Sensors {
            smc,
            fans,
            gpu,
            cpu,
        })
    }

    fn fill(&self, t: &mut Thermal) {
        for i in 0..self.fans {
            let fan = |s: &[u8; 2]| {
                let k = [b'F', b'0' + i as u8, s[0], s[1]];
                self.smc.read_flt(fourcc(&k)).ok()
            };
            t.fans_rpm.extend(fan(b"Ac"));
            t.fans_min_rpm.extend(fan(b"Mn"));
            t.fans_max_rpm.extend(fan(b"Mx"));
        }
        let gpu = self.temps(&self.gpu);
        t.temp_c = max(&gpu);
        t.temp_gpu_mean_c = (!gpu.is_empty()).then(|| gpu.iter().sum::<f64>() / gpu.len() as f64);
        t.temp_cpu_c = max(&self.temps(&self.cpu));
    }

    fn temps(&self, keys: &[u32]) -> Vec<f64> {
        keys.iter()
            .filter_map(|&k| self.smc.read_flt(k).ok())
            .filter(|&v| plausible_temp(v))
            .collect()
    }
}

/// Sensors report sentinels (-113.2, 0.0) when unpopulated.
fn plausible_temp(v: f64) -> bool {
    (5.0..=150.0).contains(&v)
}

fn max(v: &[f64]) -> Option<f64> {
    v.iter().copied().reduce(f64::max)
}

// ---- AppleSMC ----

/// `KeyInfo` for a 4-byte `flt `.
const FLT: KeyInfo = KeyInfo {
    data_size: 4,
    data_type: u32::from_be_bytes(*b"flt "),
    attr: 0,
};

const KERNEL_INDEX_SMC: u32 = 2;
const CMD_READ_BYTES: u8 = 5;
const CMD_KEY_AT_INDEX: u8 = 8;
const CMD_KEY_INFO: u8 = 9;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Vers {
    major: u8,
    minor: u8,
    build: u8,
    reserved: u8,
    release: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct PLimitData {
    version: u16,
    length: u16,
    cpu_plimit: u32,
    gpu_plimit: u32,
    mem_plimit: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct KeyInfo {
    data_size: u32,
    data_type: u32,
    attr: u8,
}

impl PartialEq for KeyInfo {
    /// Size and type only (the attributes are access flags).
    fn eq(&self, o: &KeyInfo) -> bool {
        (self.data_size, self.data_type) == (o.data_size, o.data_type)
    }
}

/// The SMC user client's struct, C layout, 80 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct SmcKeyData {
    key: u32,
    vers: Vers,
    plimit: PLimitData,
    info: KeyInfo,
    result: u8,
    status: u8,
    data8: u8,
    data32: u32,
    bytes: [u8; 32],
}

const _: () = assert!(std::mem::size_of::<SmcKeyData>() == 80);

/// An open AppleSMC user client.
pub(crate) struct Smc {
    conn: u32,
}

impl Smc {
    pub(crate) fn open() -> Result<Smc, String> {
        let name = CString::new("AppleSMC").map_err(|e| e.to_string())?;
        // SAFETY: IOServiceGetMatchingService consumes the matching dictionary; the service object is released
        // after the open, and the connection is closed on drop.
        unsafe {
            let svc = IOServiceGetMatchingService(0, IOServiceMatching(name.as_ptr()));
            if svc == 0 {
                return Err("no AppleSMC service".into());
            }
            let mut conn = 0;
            let kr = IOServiceOpen(svc, mach_task_self_, 0, &mut conn);
            IOObjectRelease(svc);
            if kr != 0 {
                return Err(format!("IOServiceOpen(AppleSMC) failed: {kr:#x}"));
            }
            Ok(Smc { conn })
        }
    }

    fn call(&self, input: &SmcKeyData) -> Result<SmcKeyData, String> {
        let mut out = SmcKeyData::default();
        let mut out_size = size_of::<SmcKeyData>();
        // SAFETY: both buffers are SmcKeyData (80 bytes, C layout) and the sizes say so.
        let kr = unsafe {
            IOConnectCallStructMethod(
                self.conn,
                KERNEL_INDEX_SMC,
                (input as *const SmcKeyData).cast(),
                size_of::<SmcKeyData>(),
                (&mut out as *mut SmcKeyData).cast(),
                &mut out_size,
            )
        };
        if kr != 0 {
            return Err(format!("SMC call failed: {kr:#x}"));
        }
        if out.result != 0 {
            return Err(format!("SMC result {}", out.result));
        }
        Ok(out)
    }

    fn key_info(&self, key: u32) -> Result<KeyInfo, String> {
        let out = self.call(&SmcKeyData {
            key,
            data8: CMD_KEY_INFO,
            ..Default::default()
        })?;
        Ok(out.info)
    }

    fn key_at(&self, index: u32) -> Result<u32, String> {
        let out = self.call(&SmcKeyData {
            data8: CMD_KEY_AT_INDEX,
            data32: index,
            ..Default::default()
        })?;
        Ok(out.key)
    }

    fn read_bytes(&self, key: u32, info: KeyInfo) -> Result<[u8; 32], String> {
        let out = self.call(&SmcKeyData {
            key,
            info,
            data8: CMD_READ_BYTES,
            ..Default::default()
        })?;
        Ok(out.bytes)
    }

    /// Whether the key exists as a 4-byte `flt `.
    pub(crate) fn is_flt(&self, key: u32) -> bool {
        self.key_info(key).is_ok_and(|k| k == FLT)
    }

    /// A key known to be `flt ` (no key-info call).
    pub(crate) fn read_flt(&self, key: u32) -> Result<f64, String> {
        let b = self.read_bytes(key, FLT)?;
        decode(FLT.data_type, &b[..4]).ok_or_else(|| "undecodable".into())
    }

    /// Any numeric key (one key-info call first).
    fn read_value(&self, key: u32) -> Result<f64, String> {
        let info = self.key_info(key)?;
        let b = self.read_bytes(key, info)?;
        let n = (info.data_size as usize).min(b.len());
        decode(info.data_type, &b[..n]).ok_or_else(|| {
            format!(
                "{}: undecodable type {:?}",
                String::from_utf8_lossy(&key.to_be_bytes()),
                String::from_utf8_lossy(&info.data_type.to_be_bytes())
            )
        })
    }
}

impl Drop for Smc {
    fn drop(&mut self) {
        // SAFETY: closes the connection opened in `open`.
        unsafe { IOServiceClose(self.conn) };
    }
}

/// A key name or data type as the SMC packs it (big-endian FourCC).
pub(crate) fn fourcc(s: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*s)
}

/// Decode a value by its SMC data type. `flt ` is little-endian (Apple Silicon); the integer and fixed-point
/// types are big-endian.
fn decode(data_type: u32, b: &[u8]) -> Option<f64> {
    Some(match (&data_type.to_be_bytes(), b) {
        (b"flt ", &[a, b, c, d]) => f32::from_le_bytes([a, b, c, d]) as f64,
        (b"ui8 " | b"flag", &[a]) => a as f64,
        (b"ui16", &[a, b]) => u16::from_be_bytes([a, b]) as f64,
        (b"ui32", &[a, b, c, d]) => u32::from_be_bytes([a, b, c, d]) as f64,
        (b"fpe2", &[a, b]) => u16::from_be_bytes([a, b]) as f64 / 4.0,
        (b"sp78", &[a, b]) => i16::from_be_bytes([a, b]) as f64 / 256.0,
        _ => return None,
    })
}

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOServiceMatching(name: *const c_char) -> *mut c_void;
    fn IOServiceGetMatchingService(main_port: u32, matching: *mut c_void) -> u32;
    fn IOServiceOpen(service: u32, owning_task: u32, typ: u32, connect: *mut u32) -> i32;
    fn IOServiceClose(connect: u32) -> i32;
    fn IOObjectRelease(object: u32) -> i32;
    fn IOConnectCallStructMethod(
        connection: u32,
        selector: u32,
        input: *const c_void,
        input_size: usize,
        output: *mut c_void,
        output_size: *mut usize,
    ) -> i32;
}

unsafe extern "C" {
    static mach_task_self_: u32;
    fn notify_register_check(name: *const c_char, token: *mut i32) -> u32;
    fn notify_get_state(token: i32, state: *mut u64) -> u32;
    fn notify_cancel(token: i32) -> u32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_and_fourcc() {
        assert_eq!(size_of::<SmcKeyData>(), 80);
        assert_eq!(std::mem::offset_of!(SmcKeyData, info), 28);
        assert_eq!(std::mem::offset_of!(SmcKeyData, result), 40);
        assert_eq!(std::mem::offset_of!(SmcKeyData, data8), 42);
        assert_eq!(std::mem::offset_of!(SmcKeyData, data32), 44);
        assert_eq!(std::mem::offset_of!(SmcKeyData, bytes), 48);
        assert_eq!(fourcc(b"FNum"), 0x464e_756d);
        assert_eq!(FLT.data_type, 0x666c_7420);
    }

    #[test]
    fn decodes() {
        let t = |s: &[u8; 4]| fourcc(s);
        // F0Ac on one of the Macs: 1721 RPM.
        assert_eq!(decode(t(b"flt "), &[0x00, 0x20, 0xd7, 0x44]), Some(1721.0));
        assert_eq!(decode(t(b"ui8 "), &[2]), Some(2.0));
        assert_eq!(decode(t(b"ui16"), &[0x96, 0x00]), Some(38400.0));
        assert_eq!(decode(t(b"ui32"), &[0, 0, 0x0c, 0x55]), Some(3157.0));
        assert_eq!(decode(t(b"fpe2"), &[0x1a, 0xe0]), Some(1720.0));
        assert_eq!(decode(t(b"sp78"), &[0x2f, 0x80]), Some(47.5));
        assert_eq!(decode(t(b"flt "), &[0, 0]), None);
        assert_eq!(decode(t(b"hex_"), &[0]), None);
    }

    #[test]
    fn pressure_names_and_sentinels() {
        assert_eq!(pressure_name(0), Some("nominal"));
        assert_eq!(pressure_name(4), Some("sleeping"));
        assert_eq!(pressure_name(5), None);
        assert!(!plausible_temp(-113.203125) && !plausible_temp(0.0) && plausible_temp(47.8));
    }

    /// The build Mac (a Mac Studio) has fans and GPU sensors: a missing reading fails.
    #[test]
    fn live_read() {
        let t = read();
        assert!(!t.fans_rpm.is_empty(), "{t:?}");
        assert!(
            t.fans_rpm.iter().all(|r| r.is_finite() && *r >= 0.0),
            "{t:?}"
        );
        assert_eq!(t.fans_min_rpm.len(), t.fans_rpm.len(), "{t:?}");
        assert!(t.temp_c.is_some_and(plausible_temp), "{t:?}");
        assert!(t.temp_cpu_c.is_some_and(plausible_temp), "{t:?}");
        assert!(t.pressure.is_some(), "{t:?}");
        let mut row = ResourceRow::default();
        fill(&mut row);
        assert!(row.fan_rpm.unwrap() >= row.fan_rpm_min.unwrap(), "{row:?}");
        assert!(!row.thermal_pressure.is_empty());
    }
}
