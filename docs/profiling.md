# Profiling Leo ranks with Instruments

`tools/instruments.py` is opt-in measurement tooling around Apple's `xctrace` (the command line of Instruments): it
reports what each Mac offers, records bounded captures of the rank processes of a live launch (CPU samples, Metal
and GPU counter data) into the launch's run dir, and exports a capture's table of contents and chosen tables as XML.
Nothing in Leo calls it, and it changes no security or privilege setting. Operations: `docs/ops.md`.

## Availability

Measured on 2026-12-16 with `tools/instruments.py discover --hosts config` (macOS 27.2.1 on both Macs):

| | host-b (rank 1, lock host) | host-a (rank 0) |
|---|---|---|
| `xcode-select -p` | `/Applications/Xcode.app/Contents/Developer` | `/Library/Developer/CommandLineTools` |
| `xcrun xctrace version` | 27.2 (27B52) | none: `xcrun: error: unable to find utility "xctrace"` |
| DevToolsSecurity (`DevToolsSecurity -status`) | disabled | disabled |
| SIP (`csrutil status`) | enabled | enabled |
| user templates (`~/Library/Application Support/Instruments/Templates`) | none (no such dir) | none |

The Command Line Tools have no `xctrace`, so **rank 0 cannot be captured until full Xcode is installed on host-a**
and selected there (`sudo xcode-select -s /Applications/Xcode.app`, a step for the machine's owner). Until then a
two-rank `record` refuses before it starts anything (`no xctrace`); `--ranks 1` records rank 1 alone.

`xcrun xctrace list templates` on host-b lists 26 standard templates and no custom ones: Activity Monitor,
Allocations, Animation Hitches, App Launch, Audio System Trace, CPU Counters, CPU Profiler, Core AI, Core ML, Data
Persistence, File Activity, Foundation Models, Game Memory, Game Performance, Game Performance Overview, Leaks,
Logging, Metal System Trace, Network, Power Profiler, Processor Trace, RealityKit Trace, Swift Concurrency, SwiftUI,
System Trace, Time Profiler.

- **There is no "GPU Counters" template** (`xctrace record --template 'GPU Counters'` exits 33: `Cannot find template
  matching name`). The **Metal GPU Counters instrument** is listed (`xctrace list instruments`, 63 instruments) and
  is added to a template with `--instrument 'Metal GPU Counters'`.
- **Metal System Trace** already records the GPU counter tables: its TOC has `gpu-counter-info`,
  `gpu-counter-value`, `metal-gpu-counter-intervals`, `metal-gpu-counter-profile` next to `metal-gpu-intervals`,
  `metal-application-encoders-list`, the shader profiler tables and the CPU `time-profile`. On a GPU-bound rank the
  extra Metal GPU Counters instrument adds one counter, RT Unit Active, and it reads zero throughout (2026-12-17,
  below): no limiter, occupancy or bandwidth counter carries values.
- **Time Profiler** samples threads on a timer (tables `time-profile`, `time-sample`). **CPU Profiler** samples on
  CPU counter interrupts (tables `cpu-profile`, `kdebug-counters-with-pmi-sample`): cycle-weighted attribution where
  Time Profiler is time-weighted. Both are listed on host-b; Time Profiler is the default of `record`.

Check again after an Xcode or macOS update: `tools/instruments.py discover [--json]`.

## Permissions

`tools/instruments.py` never runs `DevToolsSecurity`, `csrutil`, `xcode-select -s`, `sudo` or a privacy prompt.
Observed on host-b on 2026-12-16 with DevToolsSecurity disabled and SIP enabled: `xctrace record --attach <pid>`
of a process of the same user worked with Time Profiler, CPU Profiler and Metal System Trace (with and without Metal
GPU Counters), without a prompt (`--no-prompt` is always passed). Run the capture as the user that runs the ranks
(as `leoctl acquire` does).

When `xctrace` fails, `record` scans its output for permission, developer-mode, SIP, privacy, missing-template and
attach errors and prints a hint (also in the capture's metadata) saying what the owner could decide to change by
hand; it changes nothing itself.

## Recording a launch

`record` attaches one `xctrace record` to each selected rank, all hosts at once with the same `--time-limit`. The
ranks come from `<state>/launch.json` (the latest launch's rank pids, hosts and ssh aliases); with
`--launcher-pid` only the launch whose `leoctl run`/`serve` has that pid counts, and `record` waits (`--wait`,
default 120 s) until its ranks are live. Before any capture starts, every pid is checked on its host against one
identity snapshot of the process (its start time, read first and last and equal, argv[0], executable, command line
and working directory, all from one shell function, `ident`), and anything that fails refuses the whole capture
(exit 2):

- it runs leo-rank: argv[0] (`ps -o comm=`) ends in `/leo-rank`, the executable (`ps -o ucomm=`) is `leo`, and the
  command line starts with that argv[0];
- it belongs to this run: its working directory (`lsof -d cwd`) is the run's rank dir, `.../<stamp>-<label>/rank<r>`
  (leoctl starts each rank there, on either host), and its start time (the snapshot's `lstart`, read on its host) is
  no earlier than the launch's `started_at` less 60 s (clock skew between the hosts);
- a rank not marked local in launch.json needs its ssh alias (never a lookup of that pid here);
- the template (or `--instrument`) is listed on that host.

Right before starting, launch.json must still name the same launch (launcher pid, start, run dir, label), live, with
the same rank pids; and right before each attach the same snapshot is taken again and must equal the checked one
field for field (a reused pid is refused, status `refused`).

Inside the run's own lease, on the lock host (the ranks of a `leoctl run` launch, recorded for 20 s from attach):

```sh
leoctl acquire --timeout 900 --duration 300 -- bash -c '
  leoctl run --label prof -- bench --reps 1 --prompt-tokens 128 --tokens 256 &
  l=$!
  tools/instruments.py record --launcher-pid "$l" --time-limit 20 --template "Time Profiler"
  wait "$l"'
```

- `--delay S` waits S more seconds once the ranks are live, to skip startup (e.g. attaching the weights).
- `--template "Metal System Trace" --instrument "Metal GPU Counters"` for GPU intervals and counters,
  `--template "CPU Profiler"` for cycle samples, `--template-file F.tracetemplate` for a custom template (it must
  exist at the same path on every recorded host).
- `--ranks 1` records one rank; `--dry-run` checks the targets and prints the commands without recording.
- `--pid P --rank R --run-dir D` records one local leo-rank pid without a launch record (its working directory
  must be `D/rank<R>`).
- A served launch (`leoctl serve` under the acquire) works the same; send the requests while it records.

The capture runs within the lease like any other step of the session: one launch at a time (the QP rule), at most
`--time-limit` 600 s (keep the whole lease within about 5 minutes), and outside quiet hours for numbers you compare
(`leoctl quiet status` is recorded before and after in each capture's metadata when `leoctl` is on PATH).

### Output

In `<run dir>/instruments/`, per rank (`<stem>` = `rank<N>-<host>-<template>`, with `-2`, `-3` ... when taken):

| File | What |
|---|---|
| `<stem>.trace` | the raw capture (open it in Instruments). The remote rank's is copied back only once its recorder reported its end: with rsync into a hidden staging dir, every file checked against the remote listing (names and sizes), then moved here, and only then its temp dir on that host removed |
| `<stem>.toc.xml` | `xctrace export --toc` |
| `<stem>.xctrace.log` | xctrace's output |
| `<stem>.metadata.json` | rank, host, ssh alias, pid, command line, template, instruments, time limit, xctrace options, Xcode path and xctrace version on that host, start and end (UTC), xctrace's exit code, the signals sent, status, git revision of the tool, the launch (label, kind, launcher pid), quiet status before and after, a TOC summary, the remote dir of a capture left there, notes and hints |

Status: `ok` (saved, exit 0), `saved-nonzero-exit` (saved, but xctrace exited non-zero: CPU Profiler with
`--launch` exited 54 after saving, 2026-12-16), `partial` (the bundle exists but xctrace never finished saving;
renamed `<stem>.partial.trace`, may not open), `failed` (no bundle), `refused` (the recheck before attach failed),
`remote-kept` (the recorder's end was never reported, e.g. the ssh connection was lost, or the copy back failed or
came back incomplete: the capture stays in the remote temp dir that `remote_dir` and the note name, to fetch by hand;
a partial local copy is kept as `<stem>.copy-failed/`, never under a `.trace` name). `record` exits 0 when every
rank's capture was saved here, 1 otherwise, 2 when it refused to start, 130 when interrupted.

### Stopping and cleanup

Each capture runs as `bash` (here) or `ssh <alias> bash` (the other host) around `xctrace record`, which it starts
as its own process group, with a watchdog that sends that xctrace SIGINT when the tool closes its stdin (or the ssh
connection ends), SIGTERM 60 s later and SIGKILL to the recorder's process group 60 s after that. The runner ignores
SIGPIPE from its start (the recorder gets the default back), writes every report through an external `printf` that
may fail, and starts the watchdog before it reports the recorder's pid, so a transport lost at any point, even right
as the recorder starts, never leaves a recorder without its watchdog. The tool closes it
on Ctrl-C, SIGTERM or SIGHUP (e.g. the lease ending), 120 s past the time limit, or when starting another rank's
recorder fails; xctrace saves what it has on SIGINT (status `ok`, note `stopped: interrupted`). A runner still up
after the watchdog's bound gets SIGTERM and then SIGKILL, and a local recorder still alive then gets SIGKILL to its
process group, if that group is still led by the xctrace it started. Those are the only processes it signals: never
the ranks, never anything found by name.

## Exporting tables

```sh
tools/instruments.py export-schemas <run dir>/instruments/rank1-host-b-metal-system-trace.trace --list
tools/instruments.py export-schemas <trace> --schema time-profile --schema 'metal-gpu-counter-*'
```

It writes `<stem>.toc.xml` (when missing) and one `<stem>.<schema>.xml` per schema of run 1 (`--run N`) matching a
pattern (fnmatch), beside the trace (`--out-dir D`). Without `--schema`: `time-profile`, `time-sample`,
`cpu-profile`, `gpu-counter-info`, `gpu-counter-value`, `metal-gpu-counter-*`, `metal-gpu-intervals`,
`metal-application-encoders-list`, `os-signpost`, `time-info`. By hand, the same exports are

```sh
xcrun xctrace export --input X.trace --toc --output X.toc.xml
xcrun xctrace export --input X.trace --xpath '/trace-toc/run[@number="1"]/data/table[@schema="time-profile"]' --output X.time-profile.xml
```

An export file holds one `<node>` per TOC table of that schema (`os-signpost` has one per subsystem and category
filter): the schema is written once, in the first node, and later nodes hold rows without it. Values are written
once with an `id` and then as `<tag ref="id"/>`, also nested (a thread's process, a backtrace's frames and their
binaries) and across the nodes of one file.

## Reports from exports

`tools/instruments-report.py` (Python 3 standard library, offline) turns the exported tables into per-rank
summaries, folded stacks and one Perfetto trace. It reads the XML as a stream and never runs `xctrace`.

```sh
tools/instruments-report.py --run-dir <run dir> --out <dir>
tools/instruments-report.py --capture 1=<dir>/rank1-host-b-metal-system-trace --rank-dir 1=<run dir>/rank1 --out <dir>
```

`--run-dir` takes every capture in `<run dir>/instruments/` (`<stem>.<schema>.xml`, `<stem>.toc.xml`,
`<stem>.metadata.json`; the rank from `rank<N>-` in the stem) and each rank's dir `<run dir>/rank<N>` (its timeline
JSONL and `signpost-clock.jsonl`). `--capture RANK=PREFIX` names one capture's files by their common prefix,
`--rank-dir`, `--clock RANK=FILE` and `--pid RANK=PID` override the defaults. `--ranks` (default `0,1`) lists the
ranks expected: a rank without a capture gets a summary that says so. `--run N` (default 1) names the trace run the
exports are of, as `export-schemas --run N` (which writes the same file names for every run): a table whose XPath
names another run is refused, and a run missing from the TOC reads nothing.

Rows are the rank's only when their process is the rank's: its pid from `--pid`, else the capture metadata, else
the one process whose valid `leo_clock_sync` markers (as checked for alignment, below, in a signpost table that is
read) name this rank. Rows of other processes (an all-processes capture,
the AGX signposts of other apps) and rows naming no process are left out and counted; without a pid every
process's rows are kept and the summary says they are unattributed. GPU counters have no process: they are
reported and plotted as device-wide.

| Output | What |
|---|---|
| `rank<N>.md`, `rank<N>.json` | per capture: template, run, rank process, recorder status, clock alignment; CPU samples (count, weight and its unit, per thread, thread states, top frames self and inclusive); raw `time-sample` counts; GPU counters per accelerator and counter id (name, unit, samples, min/mean/max); GPU counter intervals per name and unit; GPU intervals by channel and encoders by event type (count, min/mean/max/sum ns); Leo signpost intervals and events by name (durations, unmatched begins and ends, truncated intervals), other subsystems counted; rows left out (other processes, no process, missing times or values, NaN or infinite values); every table read (instances, rows, status, time-unit check). Then **Not available / not reported**: each missing or refused item with its reason |
| `<stem>.<schema>.folded` | `time-profile` / `cpu-profile` stacks, one `thread;root;...;leaf count` line per distinct stack (flamegraph.pl, speedscope, Perfetto), most frequent first; counts are samples (`--folded-weight weight`: ns or cycles); `--thread S` keeps threads whose name contains S; at most `--folded-max-lines` (5000) lines, the rest counted in the summary |
| `instruments.json` | Chrome / Perfetto JSON of every capture: CPU samples as instants (leaf frame, top 8 frames) per thread, GPU counters with a unit as counter tracks (`"ph":"C"`), GPU intervals and encoders as slices, completed Leo signpost intervals as slices and events as instants. Process ids are `(rank+1)*1000 + 10*capture + track`, never `timeline.json`'s 0 and 1, each named by a metadata event that says the rank, track, capture, process (`pid N`, `all processes` or device-wide) and clock (`aligned, mach ns origin N` or `UNALIGNED, trace time: <reason>`); `otherData` lists the same per capture, the origins used and the timeline alignment applied. `--tracks` picks tracks, `--window-ms FROM TO` a trace-time window; over `--limit` (20000) events nothing is written (exit 1) and the summaries still are. Written without NaN or infinity |

Nothing is estimated or filled in. A value whose unit the export does not give, a column set the tool does not know
(the columns found are listed), a time that fails its check, an empty table, a schema in the TOC that was not
exported, one the template does not record, a counter described without values, missing or inconsistent clock
markers and a missing rank are all reported under **Not available** with the reason.

### Units

Each reader uses its time columns only with the engineering type it expects (`time-profile` weight `weight`,
`cpu-profile` weight `cycle-weight`, times `sample-time`, `event-time` or `start-time`, durations `duration`); another
type refuses the table, naming the column. Points (ns since the trace start) and durations and weights (ns) are used
only when every value's display text (`fmt`, e.g. `00:01.600.282`, `1.00 ms`, `12.50 µs`) agrees with the raw
number read as ns, and `cycle-weight` (CPU Profiler) when `943.98 k` agrees with the raw cycle count. A disagreement
refuses the table (status `units-refused`). A row whose time, duration or weight cannot be checked (a display text
in another form, or a negative raw value) is left out and counted, as is a row without its start or duration (a
sentinel), never read as 0; a sample without a weight counts as a sample and is left out of every weight. A table
with no checkable value at all is refused. Time Profiler's weight is time (1 ms per sample at its 1 kHz), CPU
Profiler's is cycles, not time.
A GPU counter value is matched to its `gpu-counter-info` descriptor by accelerator id and counter id; a row whose
ids cannot be read is never joined, only counted. The unit is the descriptor's `type` as given (`Percentage`).
A counter without a unit, with values but no descriptor, or with two descriptors that disagree gets a sample count
only and no counter track. Counters of one accelerator with the same name are kept apart, their track names
carrying the counter id. A counter interval's unit is `%` when
`is-percentage` says so, else count only, as a separate series. NaN and infinite values are left out and counted.
Percentages are never summed.

### Clock alignment

Per capture, with `LEO_SIGNPOST=1` on the launch and the `os_signpost` instrument in the template (docs/ops.md,
"Instruments signposts"): the `leo_clock_sync` markers of subsystem `leo` in `os-signpost` give the rank, pid,
`mach_ns`, `wall_ns` and `stop`, read from the message's typed values. Each must be an `Event` of category `clock`
emitted by the process its `pid` names. Only markers of the capture's rank and pid (`--pid`, else the pid in
`<stem>.metadata.json`) count, and each must be in the rank's `signpost-clock.jsonl` with the same values when that
file exists; the shutdown marker must follow the start marker in trace time, `mach_ns` and `wall_ns`. The offset is
`mach_ns - trace ns` of the start marker (the shutdown one when it is alone); Leo time = trace ns + offset. With
both markers their offsets must agree within `--tolerance-us` (default 100 µs). When the capture exported
`time-info` (Metal System Trace has it), it must be readable and the offset must agree within the tolerance with
its run epoch (`mabs-epoch` x timebase, the mach time of trace zero); a template without `time-info` skips this
check. A capture that fails any of these (no markers, a marker of another process or kind, a field missing, two
start markers, markers out of order or not in the clock file, an unreadable `time-info`, drift or epoch beyond the
tolerance) stays on trace time, labelled unaligned with the reason. With one marker the drift is not checked, and
the summary says so.

The captures are aligned only to their own rank's mach clock: no capture relates rank 0 to rank 1 (each Mac's
`wall_ns` is no precise cross-machine reference). The timeline origins below may carry timeline-report's
cross-rank offset; the summary says when.

For traced served prefill (`LEO_TIMELINE=1 LEO_TIMELINE_PASSES=1`, no Instruments), `tools/prefill-overlap-report.py`
aligns the ranks from the TpAllSum handshakes, checks the offset against every JACCL call, and attributes each
GPU-idle ms of each rank to one cause (TP transport by part, skew, Engram, other); method and results in
docs/design.md, "Cumulative prefill and exposed TP sums", `--self-test` for its synthetic cases.

### Same origin as timeline.json

`tools/timeline-report.py` writes `timeline.json` in µs from a per-rank origin: the rank's earliest exported
event (`timeline_*` rows and zero-timestamp GPU spans excluded) in mach ns, ranks independently zero-based, or, when
its transport handshakes give a cross-rank offset interval, a common base with rank 1 shifted by the interval's
midpoint. With `--origin timeline` (the default) this tool loads the same rank 0 and rank 1 JSONL with
timeline-report's own code (its loader and alignment), computes the same origins and puts aligned captures on them;
the summary and `otherData.timeline_alignment` state the origins and the offset applied. So:

```sh
python3 tools/timeline-report.py --rank0 "$RUN/rank0" --rank1 "$RUN/rank1" --out "$TL"
tools/instruments-report.py --run-dir "$RUN" --out "$OUT" --merge "$TL/timeline.json"
```

`--merge` copies `timeline.json`'s events into `instruments.json`, one file for Perfetto (ui.perfetto.dev, Open trace
file) or chrome://tracing, after checking that it is the one timeline-report exports from the rank JSONL on the
origins used here: per rank, every event's name, id, `ts` and duration must match one of the rank's rows, one for
one. Otherwise (timeline-report run with `--view`, `--rank` or a
`--from-ns`/`--to-ns` window, other files, or no timeline JSONL here) nothing is merged, `otherData.merged.refused`
says why and the tool exits 1; `--origin-ns RANK=NS` sets an origin by hand. `--timeline-rows NAME` adds the rank's
timeline rows whose name contains NAME (e.g. `gpu_command_buffer`, `gpu_compute_pass`) on the same origin without
`timeline.json`; their GPU spans keep the native timeline's caveat (Metal's GPU clock, docs/ops.md, "Compute-pass
timestamps"), which the track name repeats. Without a timeline (or `--origin trace`), aligned captures use their
trace start in mach ns as origin. Unaligned captures are always on their own trace time and never on the timeline's
origin.

### What the exports hold (2026-12-16)

Measured on host-b (xctrace 27.2) with three 6 s captures (`--launch`) of a small C program that emits Leo's
`leo_clock_sync` markers and `serve_schedule` intervals with Leo's format strings around a CPU loop, and no GPU
work, exported with `export-schemas` and reported by this tool (0.2-0.4 s each):

| Capture | Tables with rows | Findings |
|---|---|---|
| Time Profiler + os_signpost | `time-profile` 2501, `time-sample` 2503, `os-signpost` 1594 | stacks symbolicated in `time-profile` (frames leaf first, inlined frames marked, binaries and source lines); `time-sample` stacks are raw addresses (`kperf-bt`), counted only; `os-signpost` has 5 tables, rows in one |
| CPU Profiler + os_signpost | `cpu-profile` 10821, `os-signpost` 1548 | weight `cycle-weight`; no `time-profile`, `time-sample` or `time-info` |
| Metal System Trace + Metal GPU Counters + os_signpost | `time-profile`, `time-sample`, `os-signpost` 2184, `gpu-counter-info` 1, `gpu-counter-value` 19, `time-info` 1 | the TOC's recording settings give Metal GPU Counters `Counter Set: Performance Limiters` and Metal Application `Counter Set: (null)`; `gpu-counter-info` described one counter (`RT Unit Active`, type `Percentage`, max 100) and `gpu-counter-value` had 19 samples of it, all 0; `metal-gpu-intervals`, `metal-application-encoders-list` and `metal-gpu-counter-intervals` were exported empty; `metal-gpu-counter-profile` has a single `timestamp` column, so its counter values are only shown in Instruments; `os-signpost` also held 594 AGX ShaderTimeline signposts of other processes |

All three aligned: start and shutdown offsets differed by 5292, 5792 and 6084 ns, and in the Metal System Trace
the start marker's offset was 6292 ns below `time-info`'s run epoch, so the start marker is logged about 6 µs after
its clock read and the shutdown marker within 0.3 µs of it. The default tolerance of 100 µs is about 16x that.
**GPU-bound captures (2026-12-17).** Rank 1 of a two-Mac 16,630-token prefill (`probe prefill`, attached with
`record --ranks 1 --template "Metal System Trace" --instrument "Metal GPU Counters"`, 16 s), and five one-Mac
`prefill_moe_bench --stage NAME` chains (`xctrace record --launch`, one MoE step each): `gpu-counter-info` described
the same single counter, RT Unit Active, in every capture but one (the `down` capture exported no descriptor), and
the prefill capture's 5,297,240 `gpu-counter-value` samples were all 0; `metal-gpu-counter-intervals` and
`metal-gpu-counter-profile` were empty. So the Performance Limiters set gives no usable counter on the M5 Ultra
through the command line: saturation claims need time against measured ceilings or diagnostic kernel variants
(docs/kernels.md) instead. Not measured yet: a two-rank capture, host-a (no `xctrace`). The GPU interval, encoder
and counter-interval readers are tested on synthetic rows under the schemas exported here.
## Limitations

- One capture per rank at a time, and one `record` per launch: concurrent recordings of one process or host were
  not tested.
- Overhead: sampling and Metal tracing perturb the ranks. Never mix a profiled run's timings with timed or A/B
  measurements; profile and time in separate launches.
- Startup and save time: on 2026-12-16 a 2 s capture took 6.4 s of wall time (`xctrace record --time-limit 2s`),
  and through `record` a 3 s Time Profiler capture ran 6 s and a 3 s Metal System Trace capture 7 s from start to
  saved, plus the preflight and TOC export. Start the capture before the work you want in it (`--delay`).
- Disk (2026-12-16, an idle target): Time Profiler about 1 MB/s (3.2 MB for 2-3 s), Metal System Trace about
  10 MB/s (23 MB for 2 s; 29 MB with Metal GPU Counters). A GPU-bound rank writes more [est.]; check free space in
  `<state>` before long captures.
- Remote captures need the same rsync and ssh access `leoctl` uses; the copy-back path has run only against fakes,
  not against host-a yet (no xctrace there, above).

## Sensitive data

A capture holds the rank's command line, its full environment (the TOC lists every variable of the attached
process), paths, symbol names, memory addresses, log and signpost messages and possibly request content. Raw
traces, TOCs and exports stay in the run dir under `<state>` on the lock host; never commit or share them.
`.gitignore` ignores `*.trace`, `*.copy-failed*`, `*.toc.xml`, `*.xctrace.log` and a top-level `instruments/`.
The reports (`rank<N>.md`/`.json`, `.folded`, `instruments.json`) carry thread names, symbol names and signpost
fields of the capture: keep them with the run as well.

## Tests

`tools/test_instruments.py` (run by `tools/check.sh`, or `python3 -m unittest discover -s tools -p 'test_*.py'`)
covers the parsing (fixtures in `tools/fixtures/instruments/`: template and instrument lists, a TOC, a launch
record, `ps` cases, a host without Xcode), rank selection and refusals (not a rank, another run's rank, a rank older
than the launch, a remote rank without an alias, a changed launch record, a reused pid, an identity snapshot that
is malformed, changed while read or not a rank whatever other output says), command construction, and whole
captures against fake ranks (ad hoc signed copies of `sleep` started as `.../leo-rank` in their rank dirs) and a
fake `xcrun`, `xctrace`, `ssh` (the "remote" host is this Mac) and `rsync` on PATH: success here and remote, a
failed and an incomplete copy back and a never reported end (the remote capture kept, no local `.trace`),
permission failure with a hint, recorders that stop on SIGINT, need SIGTERM, or ignore both and get SIGKILL (also
with the runner's stdin and stdout gone, and with its stdout gone before the recorder starts), a failed second start,
and the tool itself stopped by SIGTERM.
`tools/test_instruments_report.py` covers `tools/instruments-report.py` on exports of the 2026-12-16 captures above,
trimmed to a few rows with their id/ref interning kept and paths replaced (`tools/fixtures/instruments/report/mst`,
`cpu`), and synthetic GPU interval, encoder and counter-interval rows under the exported schemas (`synthetic`):
parsing (refs across nodes and nested, schema written once, sentinels, a dangling ref, a short row), the unit
checks and engineering types (a cycle weight in `time-profile`, an unknown type), rows without a duration or
weight, CPU summaries and folded stacks (thread filter, line bound, weights, cycles), counters (percentages, no
unit, no descriptor, another accelerator, described without values, NaN and infinity, one name with and without a
unit), rows of other processes and a capture without a rank pid, truncated signposts, a table of another run and a
run missing from the TOC, the clock alignment (consistent, one marker, drift and a `time-info` epoch beyond the
tolerance, an unreadable `time-info`, missing, malformed, out-of-order, wrong-kind and other-process markers, a
clock file that disagrees or does not parse) and the unaligned fallback, missing, empty, unknown and refused
tables, the timeline origin (a round trip through `timeline-report.py` with a cross-rank offset, `--merge` accepted
there and refused for a `--view` export or without timeline JSONL), the trace's validity, tracks, window and
`--limit`, and a missing rank.
No Xcode, rank or GPU is used.
