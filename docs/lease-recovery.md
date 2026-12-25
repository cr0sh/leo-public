# Lease recovery: ending an epoch after a reboot or an ssh outage

How an operator ends a lease epoch when a host rebooted or the ssh link to a remote host was lost while the epoch
stood. Recovery only ever **ends** the epoch: nothing here makes an epoch admit again. Background: the journal and
guards ([leases.md](leases.md), sections 4–5), remote hosts and the fenced end (section 11), the commands
(section 14), and the planned end and other unplanned states (section 8). Below `host-a` is the
remote host (rank 0) and `host-b` the lock host (rank 1, where `leoctl epoch` runs); `<state>` is
`${XDG_STATE_HOME:-~/.local/state}/leo` on the host named; host names in commands are your `[[hosts]]` names.

## 0. Status

- Tested on one Mac only (2026-12-16): library and CLI tests in scratch state roots, a fake ssh, separate processes
  for the two hosts over a TCP link that can be cut or held half open, and reboots simulated by recording another
  boot session (section 9). **Not exercised on hardware**: no real reboot, panic or ssh outage of either Mac has been
  recovered with these commands.
- Unmeasured: whether a real reboot keeps the inode numbers of the state volume's files and changes their device
  numbers (the design assumes inodes persist and allows the device to change); whether the hardware UUID and the
  state volume's UUID are stable across a real reboot (assumed); how long a real half-open ssh session of a dead
  peer keeps its process alive on the other host (the end waits for it, fail closed); journal durability across power
  loss.
- Recovery tests simulate a reboot; they do not establish that recovery works after a real one.

## 1. What survives what

| Event | Gone | Persists |
|---|---|---|
| Reboot of a host | every process there, so every flock (journal lock, gate, queue tickets, grant records, timed and GPU locks, `lease.lock`, segment `state.lock`/`users.lock`), anchors with their pending offers, claim socket listeners, the resident segment's memory | the files: journal, immutable guard links and private dirs, `journal.lock`/`journal.gate`, `admission/` (tickets, grant records, segment advertisement and sockets), `leases/*.json`, the remote `<state>/lease/` (the witness, `lease.lock`, `grants/`, `sock/`, `segment/`), `install-pending`, `service.json`/`launch.json` |
| ssh outage, no reboot | anchors whose session ended (with their pending offers); a `lease-exec` whose standard input reached its end stops its command (TERM, KILL 10 s later); a `lease-hold` at that end starts its drain | everything on the lock host (grants, their children, part holders); on the remote host: half-open sessions (an anchor with offers, or a fence holding `lease.lock` and the GPU lock exclusively), claimed and detached descendants, a draining holder waiting for its users, capabilities already handed to a live `lease-exec`, old-epoch grant descriptors in live processes |

A reboot of the lock host changes its boot session, so the journal reads `boot_changed` and every command refuses
(75). A reboot of host-a changes what its anchor measures, so every lease there and the recorded fence are refused
(`WrongAnchor`). An outage alone changes no recorded identity: the existing `epoch end` works once ssh is back.

## 2. Evidence rules

1. **Same boot on a host**: nothing is concluded without that host's locks: the drain of the journal lock, the lock
   host's fence (timed lock, GPU locks and their nested GPU-test locks, grant records, segment locks) and each remote
   fence (`lease.lock`, GPU lock and its nested GPU-test lock, segment locks, all exclusive). Unchanged by recovery.
2. **Changed boot on a host** is proved only by the boot session measured **now** on that host (lock host: the
   kernel's value in the `leoctl` process; host-a: its anchor's `Measure` over the pinned batch ssh) differing from
   the recorded one, **and** everything persistent being the recorded one: the same machine (a fingerprint of the
   hardware UUID), the same volume (a fingerprint of the volume UUID), the same paths and the same inode numbers
   (lock host: both guards' private directory and owner; host-a: the lease directory and `lease.lock`). Only device
   numbers may differ across a boot. Fingerprints are SHA-256 of a label and the UUID; raw UUIDs are never stored or
   printed, messages show 12 hex digits.
3. An outage, a timeout, an unreachable host or the operator's word is **never** evidence. `--rebooted NAME` is a
   claim the measurement must confirm; it never acts alone. There is no force flag and no other path.
4. A host whose boot changed is still fenced in its new boot: its locks are taken and held until the end returns, and
   stale records, sockets and advertisements are swept.
5. Anything else refuses with nothing changed: an unreachable host, a failed measurement, a claim and a measurement
   that disagree either way, another path, inode, machine or volume, guards not in a state their phase allows, a
   configuration that differs from the recorded topology.

## 3. Prerequisites (all of them, before the first command)

- **The freeze and drain** of `docs/leases.md` section 6, confirmed and
  held throughout, from noticing the problem until `epoch status` says `none` and host-a's witness is `absent`.
  `--frozen` is your attestation of it, not a check. Nothing is installed, synced or launched meanwhile.
- **Pinned batch ssh back** to every recorded remote host: `ssh -o BatchMode=yes -o StrictHostKeyChecking=yes
  <host-a alias> true` exits 0 with no prompt. Recovery uses only the configured `[[hosts]] ssh` alias (en4); the en3
  aliases a reboot loses are not needed for it (restore them before the next launch, `docs/ops.md` section 1).
- **A compatible build on both hosts**, as synced under the epoch (normally the one that began it): the installed
  `leo` on host-b and the executable host-a's install record names, with the same wire version and journal format.
  Recovery runs host-a's recorded executable as its anchor; there is no install or sync during recovery (after a
  reboot of host-a `leoctl sync` is refused anyway). This build writes journal format 3 and speaks anchor wire
  `v:2`; older builds write format 2 and speak `v:1` (the remote grant record an anchor keeps is unchanged, still its version 1). Neither reads the other: a format 2 journal reads `corrupt`
  here ("format 2 (no machine or volume identity) is not read by this build: end that epoch with the build that began
  it"), and a peer of the other wire version is refused both ways (its frames are bad). So **no epoch may stand
  across an upgrade or a downgrade**: end it with the build that began it, then install and `leoctl sync` the new one
  on both hosts, and begin only when `leoctl epoch plan` is ready (its install check refuses hosts whose records name
  different builds). (Journal format 3 is unrelated to the install record's `format: 3`.)
- **`leo.toml` hosts equal the recorded topology** (`epoch status` shows it): same lock host, same remote hosts and
  indices. Otherwise `end` refuses (75).
- **The original state volumes.** The volume UUID and the paths and inode numbers bind the records to the volume;
  the tool cannot tell a clone or block-level restore that keeps the volume UUID and the inode numbers from the
  original, nor a machine whose platform UUID was copied. You vouch that `<state>` on each host is on the volume it
  was on at begin, not restored, cloned or migrated, and that nothing under it was edited by hand.
- **Survivors are stopped PID by PID**, after `ps -p <pid> -o command=` confirms what the PID is; never by pattern
  (`pkill`, `killall`, `kill $(pgrep …)`). The tool never kills anything.
- **`sudo sysctl iogpu.disable_wired_collector=1`** on a rebooted Mac (`docs/ops.md` section 9) only once the epoch
  is gone, before the next launch.

## 4. Decision table

Read `leoctl epoch status` (or `--json`: `state`, `phase`, `detail`, `topology`, `witnesses`) on host-b first. To
see whether host-a rebooted since begin, compare host-a's recorded boot, `leoctl epoch status --json | jq
'.topology.anchors[] | {host, boot}'`, with `ssh <host-a alias> sysctl -n kern.bootsessionuuid`. The topology is
shown only for a journal of this boot of host-b (`committed` or `pending`); in `boot_changed` it is not (the journal
is not read as this boot's). If both hosts may have rebooted, run 5.1 step 2 first (it rebinds the journal to this
boot without admitting anyone) and then compare; `epoch end --rebooted <host-a name>` checks the claim again either
way, and refuses one host-a's measurement does not confirm.

| State or symptom | Command (on host-b) |
|---|---|
| `boot_changed` (host-b rebooted) | `leoctl epoch recover --rebooted <host-b name>` (5.1) |
| `pending`, phase `ending`, after that rebind or a killed end | `leoctl epoch end --frozen --timeout S`, plus `--rebooted <host-a name>` if host-a rebooted since begin |
| `committed`; plain `end` exits 75 naming `WrongAnchor` and this document | host-a rebooted: `leoctl epoch end --frozen --timeout S --rebooted <host-a name>` (5.2) |
| `committed` or `pending ending`; `end` exits 75 because host-a cannot be reached (ssh fails or hangs) | restore ssh first; then 5.4 (or 5.2 if host-a rebooted) |
| `end` exits 75: a fence busy, a held local lock or grant record, a busy segment, a timeout | find the survivor, stop that PID, run the same command again (5.5) |
| `none`, a witness `present` on host-a (a begin rolled back, or end exit 1 `cleanup is incomplete`) | `leoctl epoch clear-witness --host <host-a name>` |
| `none`, non-empty `<state>/leases` or `<state>/admission` (an end interrupted after the journal was removed) | `leoctl epoch recover` (removes them under the journal lock) |
| `corrupt`, naming format 2 | install the build that began it, end it with that build, then upgrade (section 3) |
| anything else | unsupported (section 6): record, stop, ask the owner |

## 5. Paths

### 5.1 Lock host rebooted

1. `leoctl epoch status`: `boot_changed`; `detail` names both boot sessions. Every gated command, `end` and plain
   `recover` refuse (75) and point here.
2. `leoctl epoch recover --rebooted <host-b name>`. Under the journal lock it checks the evidence of section 2 (boot
   differs; this machine's and the private directory's volume fingerprints are the journal's; roots and paths are
   the journal's; every recorded guard identity was on one device; each standing guard directory and owner has its
   recorded inode) and rewrites the journal to this boot in one durable write, device numbers only changed. It logs
   `epoch <id>: rebound from boot <old> to this boot <new>, phase <phase>; nothing was retired`. Nothing admits
   afterwards.
   - A committed epoch (both guards intact, else `Lost`, 75) becomes `pending ending`. A managed one then exits 0
     and prints the next command: `epoch end --frozen --timeout S` (with `--rebooted <host>` for each remote host
     that rebooted too).
   - `ending` stays `ending` (guards in a state an end can leave): the same next command.
   - `intent` or `planned` (a begin interrupted before the reboot) keep their phase and are rolled back by the same
     command; then `leoctl epoch clear-witness --host <host-a name>` (it identifies and fences host-a as it measures
     it now, so it works whether or not host-a rebooted).
3. `leoctl epoch end --frozen --timeout 120` (add `--rebooted <host-a name>` if host-a rebooted too, 5.3). It drains,
   fences host-b and every remote host, removes the guards, host-a's witness, `<state>/leases` and
   `<state>/admission`: exit 0, `epoch ended; remote witnesses removed`.
4. Verify as in leases.md section 8.1: `epoch status` `none`, witness `absent`, and
   `leoctl acquire --timeout 60 --duration 30 -- true` refuses with exit 75.

The rebind is not an end that was killed after `Ending`: a normal end drained and fenced before writing `Ending`,
the rebind has not. It is non-admitting, but survivors of the old boot on host-a (an anchor with an offer, a
claimed command) may still act until the fenced end, which is why only that end retires anything.

`recover --rebooted` acts **only** on a journal of an earlier boot (`boot_changed`). On a journal of this boot in any
phase, or with no epoch, it refuses (75) with nothing changed or removed (journal, guards, witness and leftovers
stay) and names the unflagged command for that state: `epoch recover` (`intent`, `planned`, a guard-only `ending`,
no epoch) or `epoch end --frozen --timeout S` (`committed`, a managed `ending`). So a false claim never acts, and the
retry of a rebind that was interrupted after its journal write is that unflagged command, not the flagged one.

### 5.2 Remote host rebooted

1. Symptoms: scoped leases naming host-a are refused (75); plain `leoctl epoch end` exits 75 with the epoch still
   committed, naming `WrongAnchor` and pointing here. `leoctl sync` refuses too (it runs only under an all-host
   lease): do not try to install or sync before the end.
2. `leoctl epoch end --frozen --timeout 120 --rebooted <host-a name>`. Before anything is drained, a fresh anchor on
   host-a answers `Measure` (it creates nothing; a missing `lease.lock` refuses) and the measurement must be the
   recorded identity in a new boot: same machine, volume, both paths, both inode numbers; only the boot (and device
   numbers) differ. It logs `<host-a name>: rebooted since begin; its fence is bound to what its anchor measures now`.
   The claim is checked again under the drain, host-a's fence is sent that measurement (the fence measures itself
   again, so a further reboot or another machine refuses), every other host is fenced as recorded, and host-a's
   witness is removed by the measured identity.
3. Refusals, all 75 with nothing changed: host-a did not reboot ("… did not reboot since begin: run `epoch end`
   without --rebooted …"), a persistent difference ("not the recorded anchor: <what> differ"), a failed measurement
   ("cannot measure its anchor").
4. Verify as in 5.1 step 4; then set the sysctl on host-a.

### 5.3 Both hosts rebooted

5.1 step 2 first (the end refuses while the journal is `boot_changed`), then `leoctl epoch end --frozen --timeout 120
--rebooted <host-a name>`.

### 5.4 ssh outage without a reboot

While host-a cannot be reached every end refuses (75) within its `--timeout`; the journal, guards and witness stay (see section 8 for what a refused end may already have swept);
fail-closed behaviour, not a reason to look for another path. Restore the pinned ssh (prerequisites), then run the
plain `leoctl epoch end --frozen --timeout 120`. Survivors on either host (a claimed command, a detached descendant,
a half-open anchor or fence) make it wait and time out (75): 5.5. If the planned end is not the goal and nothing else
went wrong, the epoch may simply stay committed once ssh is back.

### 5.5 A busy end: find and stop survivors

Some holders are waited for until `--timeout`, others refuse at once; either way the end exits 75 and the epoch stays
as it was (section 8). Waited for until the deadline: the drain (a live lease or part holder holding the journal lock
shared), host-b's timed lock's gate and timed lock, each local GPU lock and nested GPU-test lock (`<gpu lock>.run`),
a held grant record, and on host-a the fence's wait for `lease.lock`. Busy at once, no wait: a segment's state or
users lock (host-b or host-a), host-a's GPU lock or nested GPU-test lock once its fence holds `lease.lock`, a held
record on host-a, and any evidence that cannot be read (a FIFO, a link or another non-regular file at a lock or
record name, a malformed segment advertisement). The message names what is held or unreadable. On host-b:

- `on the lock host, the timed lock … is held` (or its gate, `host N's GPU lock`, `host N's nested GPU-test lock`): a
  check (`tools/check.sh` holds the timed lock shared), a GPU test (a GPU test under a lease holds `gpu.lock.run`) or
  a detached descendant of a grant. `lsof <state>/timed.lock <state>/timed.lock.gate <state>/gpu.lock
  <state>/gpu.lock.run`. `… cannot be read (…)`: something that is not a regular file stands at that name; record it
  and ask the owner (section 6).
- `on the lock host, the grant record … is held`: a process that kept a grant record's descriptor. `lsof` on that
  path.
- `host N's segment: … is held`: a holder or user of a lock-host segment. `lsof <state>/admission/segment/*/*.lock`.
- a drain timeout: a live lease or segment part holds the journal lock shared. `leoctl --json status` (`leases`,
  `segments`), `lsof <state>/epoch/journal.lock`.

On host-a (`ssh <host-a alias> '…'`), a busy or unanswered fence: `pgrep -lf 'lease-anchor|lease-exec|lease-hold'`
(a list, never a kill list), `lsof <state>/lease/lease.lock <state>/gpu.lock <state>/gpu.lock.run <state>/lease/segment/*.lock`.
half-open anchor or fence of a dead lock host keeps `lease.lock` until the remote sshd notices; stop that PID.

For each PID: `ps -p <pid> -o command=`, then `kill <pid>` (`ssh <host-a alias> kill <pid>` on host-a); SIGKILL only
after confirming again. Then run the same end command again.

### 5.6 Interrupted recovery, or a reboot during it

Every step is repeatable; run the **same command again**:

- `recover --rebooted` killed or rebooted mid-write: the old journal (`boot_changed`: run it again) or the new one
  (of this boot: `recover --rebooted` now refuses and names the unflagged command, `epoch recover` or `epoch end
  --frozen --timeout S`; run that). Another reboot after it: the journal is `boot_changed` again; run
  `recover --rebooted` again.
- `end --rebooted <host-a name>` killed before `Ending`: still committed; after it: `pending ending`. Either way the
  same command, with the same `--rebooted`, finishes it (the journal keeps the recorded anchor; without the flag it
  refuses with `WrongAnchor`). Another reboot of host-a meanwhile: the same command measures it again.
- End exit 1 `the epoch ended, but cleanup is incomplete`: `leoctl epoch clear-witness --host <host-a name>`; with
  no witness left it finishes a removal interrupted between its rename and its deletion. Leftover `leases/` and
  `admission/` with no epoch: `leoctl epoch recover`.

### 5.7 After the epoch is gone

`sudo sysctl iogpu.disable_wired_collector=1` on every rebooted Mac, and restore the en3 aliases
(`docs/ops.md` sections 1 and 9). Only the bootstrap commands work until a new epoch; use
`docs/leases.md` section 7 for a fresh id and a new remote lease directory.

## 6. Supported and unsupported states

Supported, by the commands above: an ssh outage with or without survivors (once ssh is back); a lock-host reboot in
any journal phase; a remote-host reboot; both; a further reboot or outage during recovery; an interruption at any
step.

Unsupported, refused with nothing changed. Keep the rule in leases.md section 8.2: **record** (`leoctl epoch status
--json`, the journal, `ls -lO <state>/epoch <state>/epoch-private <state>/lock <state>/dfly2-lock`, the error),
**stop, and ask the owner** of the deployment; never edit or remove the lock, guards or journal by hand.

| State | Why there is no tool path |
|---|---|
| a host that stays unreachable | no measurement, no fence: nothing proves its holders gone |
| host-a's lease directory or `lease.lock` recreated, moved or missing; other paths | another inode or path: what the epoch's holders hold cannot be fenced |
| another machine or volume (rebuilt, replaced, migrated, a restored volume with new identifiers) | not the recorded host (`RebootUnverified` on host-b, a refused claim on host-a) |
| guards damaged or tampered with: `lost`, or a rebind refused for a replaced private directory or a guard state its phase cannot leave | the journal no longer describes what stands |
| `orphan`, `corrupt`, `roots_mismatch`, `unreadable` | damage or misconfiguration, not an outage |
| an older journal (format 2) or an advertisement that does not read (an older format) | one build per epoch (section 3); a fence fails closed on an unreadable advertisement, sweeping nothing |
| mixed builds (a wire version mismatch, a missing anchor applet) | the anchor cannot be spoken to |
| configured hosts that differ from the recorded topology | the roots would not be the epoch's |

## 7. Accounting: why ending is safe

| What | After a reboot or outage | How the end accounts for it |
|---|---|---|
| stale admissions, queue tickets | dead flocks on host-b | the drain finds no live holder; the end removes `admission/` and `leases/` |
| pending offers | live only inside an anchor, which holds `lease.lock` shared | a reboot ended the anchor; otherwise the fence's exclusive `lease.lock` waits for it |
| capabilities | single use, bound to the epoch id, need that anchor's pending offer | refused after the recovery and under any later epoch (new id, new lease directory) |
| surviving descendants | only on a host that did not reboot | the drain and the fences wait for them (75 at the timeout); the operator stops them (5.5); the tool never kills |
| segments, advertisements | holders hold the journal lock or `lease.lock`; files persist | fenced and swept; an advertisement published in another boot matches by inode only (its holder died with that boot), one of this boot by device and inode; an unreadable one fails closed |
| old-epoch grants | descriptors may survive on a same-boot host | `verify` needs the committed journal of their id and boot: refused after a rebind or end; their holders keep the end waiting |
| a late `Hello` of a dead broker | a frame in flight | refused (`Fenced`, or `WrongAnchor` on a rebooted host or when the lease directory's name no longer names the directory it measured), or it holds only `lease.lock` until its link ends and the fence waits for it |
| `install-pending` | persists on host-a | used only by admissions, which refuse; ignored once its epoch id no longer matches |
| the witness `<state>/lease` | persists on host-a | each fence pins the lease directory by a descriptor, and once it holds `lease.lock` checks that the name still names it (a fence delayed across a retirement and a successor's begin refuses, touching nothing) and sweeps only through it; the witness is removed after the fenced end, by the identity fenced (the measured one for a rebooted host), checked and renamed under the witness lock, then deleted; a retry finishes an interrupted removal |

Every `epoch end` (also a healthy one) now fences host-b beyond the journal lock: after the drain it takes the timed
lock's gate, the timed lock, each local GPU lock and then each one's nested GPU-test lock (`<gpu lock>.run`)
exclusively, each waited for until `--timeout`, then waits until no grant record is held, then tries the segment
locks once. Host-a's fence takes its GPU lock and nested GPU-test lock the same way, at once. A running check or GPU
test on host-b therefore delays the end and makes it exit 75 at the timeout, the epoch unchanged; a detached process
that kept only one of those descriptors blocks it the same way. A lock file that does not exist is free and is not
made (except host-a's GPU lock, which a fence makes as a lease's try does); a lock file or record that is not a
regular file (a FIFO, a link), or a segment advertisement the normal reader refuses, is unreadable evidence: the end
refuses at once, never blocking on it and never taking it for a free lock or an unheld record.

## 8. Exit codes

| Code | `epoch recover [--rebooted H]`, `epoch end --frozen --timeout S [--rebooted H]...` |
|---|---|
| 0 | done; for `recover --rebooted` of a managed epoch: rebound, and the next command printed |
| 1 | `end`: the epoch ended but cleanup is incomplete (`clear-witness`); any lifecycle command under a lease |
| 2 | usage: an unknown `[[hosts]]` name; `--rebooted` given twice for one host; a bad or missing flag |
| 4 | not on the lock host; `end` without `--frozen`; `recover --rebooted` naming a remote host (use `end --rebooted`); `end --rebooted` naming the lock host (use `recover --rebooted`) |
| 75 | refused, with the journal, the guards and host-a's witness as they were: `boot_changed` without the claim; a claim the measurement does not confirm; an unreachable host; a busy or unreadable lock, fence or segment; a timeout; any unsupported state. `recover --rebooted` and the claim checks of `end --rebooted` refuse before anything is touched. An `end` refused after its fences began may already have swept stale bookkeeping on the hosts it fenced first (a dead holder's segment advertisement and sockets on host-b, unheld records and sockets on host-a), and its drain leaves `<state>/epoch/journal.gate`; none of that is authority |

No new subcommand, JSON event or exit code. `epoch status --json` shows each recorded anchor's `machine` and
`volume` fingerprints in `topology.anchors`.

## 9. Tests

All on one Mac, scratch roots, no GPU (2026-12-16):

- `crates/leo-lock/src/epoch_tests.rs`: `a_rebind_binds_a_journal_of_another_boot_without_committing_it`,
  `a_rebound_managed_epoch_still_needs_its_fences`, `a_rebind_accepts_renumbered_devices`,
  `a_rebind_without_the_evidence_is_refused_and_changes_nothing`, `a_crash_inside_the_rebind_lands_on_one_side`,
  `a_reboot_at_any_begin_or_end_step_is_rebound_and_finished`.
- `crates/leo-lock/src/anchor_tests.rs`: `a_delayed_fence_never_acts_on_a_successor_lease_directory`,
  `a_reboot_is_the_recorded_anchor_in_another_boot`,
  `measure_makes_nothing_and_a_rebooted_host_is_fenced_as_measured`,
  `a_peer_of_another_wire_version_is_refused_both_ways`.
- `crates/leo-lock/src/broker_tests.rs`: `a_holder_of_only_the_nested_gpu_test_lock_blocks_the_end`,
  `malformed_lock_evidence_refuses_the_end_at_once`, `a_rebooted_remote_host_is_ended_only_with_its_verified_measurement`,
  `a_rebooted_lock_host_rebinds_and_ends_with_its_fences`.
- `crates/leo-lock/src/segment_tests.rs`: `segment_fence_compares_devices_only_within_the_publishers_boot` (also
  malformed but parseable advertisements: another host, no or other hosts, bad ids or key, a non-canonical boot).
- `crates/leo-lock/src/wire_tests.rs`: `remote_records_round_trip_and_refuse_damage` (frames version 2, the remote
  record still version 1).
- `crates/leo-lock/src/journal_tests.rs`: `every_corrupt_journal_is_refused_and_left_alone` (format 2, missing or bad
  fingerprints).
- `crates/leo-lock/tests/epoch_process.rs`: `a_death_inside_the_rebind_lands_on_one_side`,
  `two_processes_racing_rebind_get_one_rebound_journal`.
- `crates/leo-lock/tests/remote_process.rs`: `a_lock_host_reboot_with_a_host_a_survivor_and_a_stale_capability`,
  `recovery_ends_race_late_brokers_and_each_other`; the outage cases `the_end_fails_closed_on_an_unreachable_fence`,
  `the_end_waits_for_remote_holders_and_descendants`.
- `crates/leo-lock/tests/admission_process.rs`: `a_detached_holder_of_one_grant_descriptor_blocks_the_end`.
- `crates/leoctl/src/epoch.rs` (`witness_tests`): `the_witness_is_staged_and_removed_by_identity`,
  `a_late_removal_never_touches_a_successor_witness`, `an_interrupted_removal_is_finished_by_the_next_one`.
- `crates/leo/tests/lease_epoch.rs` (the CLI, fake ssh): `a_lock_host_reboot_is_rebound_then_ended`,
  `the_retry_after_an_interrupted_rebind_is_the_unflagged_command`,
  `a_lock_host_reboot_during_begin_is_rolled_back`, `a_false_lock_host_reboot_claim_is_refused`,
  `a_remote_reboot_is_ended_with_its_measurement`, `unverified_remote_reboot_claims_are_refused`,
  `an_ssh_outage_fails_closed_until_it_ends`, `an_interrupted_recovery_end_is_finished_by_the_same_command`,
  `leftovers_of_an_interrupted_end_are_removed`; `crates/leo/tests/lease_audit.rs` shows every gated command
  refusing (75) in `boot_changed`.
