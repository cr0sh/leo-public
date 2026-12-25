# Leo leases

Operations: [docs/ops.md](ops.md). Reboot and ssh outage: [docs/lease-recovery.md](lease-recovery.md).

## 1. Overview

Leo uses scoped leases under a committed epoch. A lease names the hosts, the timed-lock mode and whether it
uses a resident segment. The lock host admits requests; remote anchors and inherited file descriptors hold and
enforce the grant where it is used. Timed work takes the timed lock exclusively. Independent GPU work can use
a single host without taking the timed lock. Neither can overlap other lease work on the same host.

The examples call rank 0 host-a (remote) and rank 1 host-b (the lock host). Use your `leo.toml` names and
SSH aliases. `<state>` means `${XDG_STATE_HOME:-~/.local/state}/leo` on the host named. Run `leoctl` on the
lock host unless noted. For the first installation start at [section 7](#7-begin).

## 2. State directory, gate and witness

A host's lease paths are in its state directory (`leo_lock::Layout`): `epoch/` (journal), `epoch-private/`,
the guarded names `lock` and `dfly2-lock`, `admission/`, `timed.lock`, `gpu.lock`, `lease/` (a remote
host's lease directory), and `leases/` (advisory owner files). Host indexes are ranks from `leo.toml`.

The read-only gate is a snapshot. A committed journal permits scoped operations; admission checks again under
the shared journal lock. A missing journal without a guard is no epoch, provided the witness is also
proven absent. A lone `epoch/` or `epoch-private/` directory is unreadable; a guard link with no journal is
orphaned. Any pending, damaged or unreadable state fails closed for work.

A remote host has no journal. Its witness is `<state>/lease`, whose identity the lock host records in the
journal. Begin makes it before commit. End removes it only after fencing that host. A crash can leave it after
a rolled-back begin or a fenced end; use `epoch clear-witness` (section 14). A file, a symlink, or an error
looking up the witness is not proof of absence. An unleased rank never runs, even without a witness.

## 3. Commands by state and exit codes

| Command | No epoch | Committed, outside a lease | Committed, under a lease | Other state |
|---|---|---|---|---|
| `status`, `quiet`, `thermal` | works | works | works | works |
| `epoch` commands | section 14 | section 14 | 1 | section 14 |
| `sync` | bootstrap sync | 75 | every host, timed exclusive | 75 |
| Plain `stop` | stop recorded service and ranks | 75 | every host, shm none or attach | 75 |
| `stop --service` | stop recorded service | stop supervisor | 75 | 75 |
| `lease verify` | 75 | 1 (not under a lease) | read-only verification | 1 without a lease; otherwise verifies local or remote authority |
| `acquire` | 75 | section 13.1 | 1 (no nesting) | 75 |
| `run` | 75 | 75 | every host, shm none or attach | 75 |
| `serve` | 75 | cooperative | exclusive with attach | 75 |
| `hold`, `segment`, `request-release` | 75 | section 12 | 75 | 75 |
| `leo-rank` work | 75 | 75 | verify authority for this host | 75 |

Without an epoch, commands that need one refuse before starting and direct you to `leoctl epoch plan` and
`leoctl epoch begin --frozen` on the lock host. Help does not start work. A lease that fails verification cannot
authorize work in any state. With no epoch and `LEO_LEASE` set, bootstrap `sync`, `stop`, `stop --service`
and `epoch` refuse with 75 and say to unset `LEO_LEASE`.

| Code | Meaning |
|---|---|
| 75 | lease or state refusal, admission timeout, or a verification failure before starting work |
| 4 | invalid command scope, missing or mismatched install record at preflight, blocked epoch plan or begin, or missing `--frozen` |
| 2 | invalid argument (including an unknown flag), host name or flag combination |
| 1 | command-specific failure (including nested acquire or running a lock-host-only command elsewhere) |

`acquire` passes through the child's exit code (124 when its duration expires, 128 + signal number for a
signal). Commands may define additional exit codes; see [the script output contract](ops.md#schema-1).

## 4. The two guards

The lock host guards both names where an older build could create a coarse mutex directory:

| Name | Legacy users |
|---|---|
| `<state>/lock` | `acquire` and `run`, and `hold` of older builds: the whole-machine mutex |
| `<state>/dfly2-lock` | no command of this build; `leoctl hold --dfly2` of builds up to the tag `dfly2-last` |

A guard on `lock` alone does not stop such a hold. The journal and recovery therefore name both. Remote work is fenced separately.

Each guard is an immutable symbolic link at the public name pointing at a private immutable directory
`<private_dir>/<id>-lock` or `<private_dir>/<id>-dfly2-lock` (unique per epoch and per name) that holds an `owner`:

```
purpose: upgraded lease epoch <id>; use the installed leoctl
host: leo-epoch
holder: epoch-<id>
since: <one line>
```

No numeric holder and no real host name, so the legacy reaper never judges it stale. `dfly2-lock` is published first,
`lock` last. Against an intact, flagged guard (measured in scratch
directories on APFS):

| Legacy path | Result |
|---|---|
| `Lock::acquire` (auto, whole) | waits, times out |
| stale reaper (owner 120 s old) | does not qualify it; nothing moved |
| `release_dir`, `has_resident_owner` | `NotOurs`; not resident |
| `rename`, `unlink`, `remove_dir_all` of the name | `EPERM` |
| `mkdir` or `symlink` at the name | `EEXIST` |
| writing `owner` or `release-request` inside | `EPERM` |

What the guard does not stop: a reaper that read an earlier owner and stalled can still rename the link in the
window between `symlink` and the flag at publication, and between unflagging and `unlink` at removal. Both windows are
detected (`Displaced`, `Foreign`), not prevented. Removal uses `unlink(2)` only, which cannot remove a successor's
directory.

## 5. Journal and statuses

One file `<journal_dir>/journal`, written by the holder of `<journal_dir>/journal.lock` (`Epoch::lock`: a CLOEXEC
flock taken non-blocking: a held lock is `Busy`, never a wait; process death releases it, and children never inherit
it). Every mutation (`begin`, `recover`, `end`) is a method of the held lock.

- Format: a line `leo-epoch-journal 3 <body_len> <sha256>`, the JSON body, a newline. At most 64 KiB; unknown
  fields, a missing field, a bad length, hash, version or UTF-8, a non-regular file or a symlink, or an inconsistent
  record (phase vs. fields, duplicate guards, private paths outside `private_dir` or without the id, a malformed
  topology or fingerprint) make it `Corrupt`. Older formats are `Corrupt` and never migrated. A record longer than 64 KiB is never written:
  `begin` checks the widest version it will write (committed, identities and sequence at their widest) before it
  writes `Intent`, and refuses (`InvalidParams`, nothing made); a write checks again.
- Durability: write a new temp file (`O_EXCL|O_NOFOLLOW`, 0600), `F_FULLFSYNC` it, `rename` it onto `journal`,
  `F_FULLFSYNC` the directory. A reader sees the old record or the new one whole. Stray temps are removed by the
  next lock holder. Each write increments `seq` and checks the file's `seq` first: a journal changed by anything
  else is `Changed`.
- Not proven: power-loss safety. Tests check the order (file sync, rename, directory sync) and crashes between the
  steps; `F_FULLFSYNC` is trusted to do what it documents.
- The record carries the id, the boot session (and `kern.boottime`, for messages only), the fingerprints of the lock
  host's hardware UUID and of the private directory's volume UUID (SHA-256 of a label and the UUID; raw UUIDs are
  never stored or shown), the roots, the owner's hash and length, per guard the public and private paths and, from
  `Planned` on, the identities (device and inode) of the private directory and its owner, and its binding, always
  written (never defaulted):
  - `guard_only` (`Locked::begin`): the guards alone. It admits nothing (admission and `verify` refuse it,
    `Unbound`), and `Locked::end` ends it.
  - `managed` (`Locked::begin_managed(params, &topology)`): the topology from `AdmissionRoots::topology(anchors)`,
    which must be over this epoch's roots: the admission directory, the timed lock, the lock host and per host its
    GPU lock path (local) or the identity its anchor measured (remote; section 11). `topology` needs exactly one
    anchor identity per remote host: a missing one, a duplicate, one of a local host or of no host, a malformed one
    (also paths with control characters, or paths whose JSON escapes would make the largest `Hello` or `Fence` that
    names it overflow a frame, so no epoch is bound to an identity its end could not send) or two that measured the
    same lease directory or lease lock (in one boot, whatever their host indexes) are refused.
- Checks on every read, in order: the file is whole and consistent (else `Corrupt`), its roots are the caller's
  (else `RootsMismatch`), its boot is this boot (else `BootChanged`). Each refuses with nothing changed. Admission,
  `verify` and `end_epoch` also require the `Admission`'s epoch to be over its roots' epoch roots (an `Admission`
  of two epochs' roots would lock one journal and read the other), checked before any lock is taken, and a managed
  journal whose topology equals the admission roots exactly; else `Unbound` (`AdmissionError`, `EndError`) or
  `StaleEpoch` (`verify`). Admission compares the topology under the shared journal lock it then keeps (section 10,
  step 2), `verify` while the grant holds that lock, and `end_epoch` before it drains or fences anything and again
  under the drain (section 11).

Phases:

```
(none) --begin--> Intent --> Planned --> Committed --end--> Ending --> (journal removed)
```

| Crash at | On disk | `recover` |
|---|---|---|
| `Intent` write, before its rename | nothing | `NothingToDo` |
| `Intent` written, private dirs being made | journal; 0-2 unflagged private dirs, owner maybe partial | remove a private dir only if it is exactly what create makes (unflagged dir holding at most an unflagged regular `owner` no longer than the recorded text, and that text when as long), remove journal: `RolledBack`; anything else, or a link to it at a public name: `Unresolved`, journal kept |
| `Planned` write, or any seal/publish/verify step | private dirs sealed or not; 0, 1 or 2 links, flagged or not, maybe displaced | retire both by identity, remove journal: `RolledBack` |
| `Committed` written (also `end` stopped before its `Ending` rename) | both guards intact | nothing: `Committed` |
| `Ending` written, or any retire step | guards partly removed | guard-only: retire both by identity, remove journal: `Ended`; managed: refused (`NeedsFences`), nothing changed: `end_epoch` resumes it with fresh fences |
| journal removed | nothing | `NothingToDo` |

A crash inside any journal write lands on the old or the new phase's row, never between.

- The identities are journaled before either guard is sealed or published, so no crash can leave a guard the
  journal does not know.
- `Committed` is written only after both guards verify: link flagged and pointing at the recorded private path,
  directory and owner identities as recorded, owner bytes match the recorded hash. A failed check rolls back
  (`NotVerified`).
- `Ending` is written before the first flag is cleared, so a crash during removal resumes forward, never back.
- Before commit, recovery rolls back and does not resume: nothing was granted, and `begin` simply runs again with a
  new id and new private paths, so a stale record can never match a new guard.
- `begin` is one attempt: a name already taken is `Contended(name)`, a displaced link `Displaced(name)`, a failed
  verify `NotVerified`, all after rolling back (a rollback that cannot finish turns into `Unresolved`). It refuses
  before making anything: an existing journal (`AlreadyActive(phase)`; `begin` never repairs, run `recover` or
  `end`), an orphan guard (`Orphan`), an existing private path (`PrivateExists`), a bad id or `since`
  (`InvalidParams`).
- `end` from `Committed` (intact or not) writes `Ending`, retires both by identity and removes the journal last;
  from `Ending` it resumes. Before commit it refuses (`NotCommitted(phase)`; `recover` rolls back), and with no
  journal it is `NoEpoch`. A managed epoch, committed or ending, it refuses with nothing changed
  (`NeedsFences`): its grants may hold remote hosts and segments this method cannot see, so only `end_epoch`
  (section 11), with the drain, every local segment and every remote host fenced, writes `Ending` or resumes it.
  The same holds for `end_hooked`; `recover` refuses a managed `Ending` the same way (before commit it rolls back
  as for a guard-only epoch: nothing was granted).
- Cleanup that cannot finish (a foreign file in a private dir, a replaced private dir, an entry of ours still
  standing) keeps the journal and returns `Unresolved`; repeating it does the same until the operator removes the
  foreign entry.
- Rebind after a reboot of the lock host (`Locked::rebind`, `docs/lease-recovery.md`): under the journal lock, only
  for a journal of another boot (`SameBoot` otherwise) whose machine and volume fingerprints are measured again here,
  whose roots are the caller's, whose guard identities were on one device and whose standing guard directories and
  owners have their recorded inodes (`RebootUnverified` otherwise). One durable write moves the record to this boot,
  rewriting only the device numbers: `Committed` (guards intact, else `Lost`) becomes `Ending`; `Ending` and
  `Planned` keep their phase when the guards are in a state that phase can leave; `Intent` keeps its own. It never
  writes `Committed`, admits nothing and retires nothing: a managed epoch still ends only through `end_epoch`, and
  an uncommitted one is rolled back by `recover`. A crash leaves the old journal or the new one.

The journal's status reports `NoEpoch` or the phase of a valid record, `Lost` if a committed guard is no longer
intact, `Orphan` for a guard with no journal, or `Corrupt`, `BootChanged`, `RootsMismatch` or `Unreadable`.
A guard-only journal admits nothing. A managed epoch ends only with fences; see sections 8 and 14. A directory or
foreign symlink at a public name after the recorded guard is gone is reported as foreign and not removed.
Tampering by an owner who can clear the flag is detected, not prevented.

## 6. Freeze and drain

Guards cover only clients that reach the canonical lock names after publication. Neither commands already
past their checks nor commands using other paths are fenced by them. Freeze before begin or end and keep the
freeze through the result. The scans below are diagnostics, not the barrier.

1. Announce the freeze to everyone who can start work on either host. Stop submissions of acquires, runs,
   fills, serving, checks, GPU tests, syncs, scheduled or delayed launches and session scripts, including any
   command that starts Leo by raw SSH. Do not start more work from a separate installation.
2. Let submitted work exit, including children on both hosts. With a committed epoch, stop cooperative
   serving with `leoctl stop --service`, drain exclusive sessions, then issue `leoctl request-release 120` and
   wait for the holders to exit. See section 8 for survivors. With no epoch, inspect any previous installation's
   work before running the bootstrap `sync` or `stop`: neither is interlocked with a session of an older build.
   In particular, `leoctl status` does not report an older build's coarse holder. Read `cat <state>/lock/owner`
   when it exists; `epoch plan` names a blocking directory. Stop only identified PIDs, never by pattern.
3. Unset `LEO_LEASE` and `LOCK` in the lifecycle shell. The latter is not an override for Leo; begin blocks it
   because older builds still honor it and could bypass the guards. Check both hosts' `command -v leo leoctl
   leo-rank leo-shmd` and verify the aliases are relative symlinks to the one installed `leo`.
4. On both hosts, check `pgrep -lf 'leo-rank|leo-shmd|leoctl|lease-anchor|lease-exec|lease-hold'`,
   `lsof <state>/gpu.lock <state>/timed.lock`, and the PIDs in `<state>/service.json` and `<state>/launch.json`.
   Before begin, both guarded names must be absent. These checks cannot see a queued exec or a launch that has
   not begun. The freeze must also cover shells, delayed launches, syncs in flight and untracked legacy fills.
5. Before begin, run the read-only `leoctl epoch plan`. Resolve every blocker; a ready plan does not prove
   the freeze.

## 7. Begin

For a fresh installation, build and install on the lock host, edit `leo.toml`, then run `leoctl sync` with no
epoch. Verify both `<state>/install.txt` records are format 3 and name the same executable SHA-256. See
[Build and install](ops.md#2-build-and-install). This is a bootstrap sync, not an acquire. If an epoch is already
committed, use the in-lease sync in section 13.6 instead.

Before enabling a new deployment, check that the guard operations work on the state volume (see section 17),
that pinned batch SSH works non-interactively with the host key already known, and that the build passes
`tools/check.sh` and `tools/check-long.sh`. Unix socket paths must fit 103 bytes. Check
`<state>/admission/segment/1/sock/<32 hex>.fd` on the lock host and
`<state>/lease/segment/sock/<32 hex>.fd` on the remote host, with each host's actual state path.

Under the freeze of section 6:

```sh
leoctl epoch plan
leoctl epoch begin --frozen --timeout 60
leoctl epoch status
leoctl --json status
```

Proceed only from a ready plan. `--frozen` attests to the freeze; it does not perform it. Expect
`committed` with a present witness on host-a. If begin fails, read `epoch status` and follow section 8.
A witness left by a rolled-back begin is removed with `epoch clear-witness`, not by hand.

Validate before allowing regular work. Keep each hardware session short and leave at least 24 GB available
on each host. For timed measurements record quiet status before and after, and label throttled results.

1. Probe admission on just the lock host, just the remote host and both hosts. For a dry launch on both:
   `leoctl acquire --hosts all --timed exclusive --timeout 120 --duration 180 -- leoctl run -- hello`.
   Both ranks should exit 0, and no lease, rank or anchor should remain. An unleased launch must refuse.
2. If exercising end, use section 8 before filling. Check the witnesses are gone and acquire refuses with
   75; repeat plan and begin before continuing.
3. Start `leoctl hold --ttl 1800 --timeout 120` in its own session. Use `tools/mem-sample.py` on both hosts
   during the fill; available memory should stay at or above 24 GB. Check the advertised generation matches
   on both hosts. An attached `hello` exercises the entry checks but does not map the weights.
4. Start `leoctl serve` in its own session, then send a short chat request to check a real attach. Test
   cooperative yield with a short single-host acquire if the deployment will use it. Stop with
   `leoctl stop --service`; the weights remain resident. For exclusive serving, use an all-host attach
   acquire around `leoctl serve`. During service, independent unleased GPU tests wait for the GPU lock:
   they cannot ask a service to yield.
5. Recheck `status --json` and `epoch status` after each session. Check for stray ranks, anchors and
   `lease-exec` processes; expect a remote `lease-hold` only when keeping a segment. Lift the freeze for
   validated scoped work only. No raw launches, older binaries or direct SSH session scripts.

## 8. End, rollback and damaged states

### 8.1 Planned end

1. Stop submissions. **`leoctl stop --service` comes first**: a live cooperative service holds a grant (every host,
   attach), so `leoctl epoch end` with one running waits on that grant and times out (75, epoch still committed). It is
   allowed under an epoch and stops the service in any state of its supervisor; wait for `status` to show no service
   and no stray rank. If the state is `stop_unverified` the grant stays alive through the ranks' inherited
   descriptors, and **no `leoctl` command ends it**: plain `leoctl stop` is refused (75) outside a lease and
   `acquire --hosts all -- leoctl stop` would wait on the very grant the ranks hold. Read the rank pids from
   `<state>/launch.json` (`ranks[].pid`, `host`; the run dir's `status.json` too) and `kill <pid>` on the lock host,
   `ssh <host-a alias> kill <pid>` on host-a, pid by pid, never by name or pattern; the lease then ends with the last
   holder (check `leoctl status` `leases[].live` and `leoctl epoch status`). Escalate one pid to SIGKILL only after
   `ps -p <pid> -o command=` confirms it is still the recorded rank. A "launch is active" refusal is ended from its
   own lease (stop the `leoctl acquire` that runs it), not by plain `leoctl stop`. Then let `acquire` sessions (and an
   exclusive serve under one) end, or stop them with the signal of the session you started. A segment its service
   started (`leoctl hold`) outlives it: step 2.
2. Release segments: `leoctl request-release 120`. `leoctl segment` says `none` and `status` shows no live segments.
   Wait for the holders to exit; returning from the release command does not prove the pages have been reclaimed.
3. Confirm nothing holds a lease: `leoctl --json status` has no live lease, `lease_queue` empty.
4. `leoctl epoch end --frozen --timeout 120` (with the freeze of section 6 held). It drains, fences host-b (the timed
   lock and its gate, the GPU lock and its nested GPU-test lock `gpu.lock.run`, every grant record, all waited for
   within `--timeout`, then the segment locks, tried once: a running check or GPU test on host-b makes it exit 75, the
   epoch still committed; a lock file or record that is not a regular file refuses at once) and host-a, removes the guards,
   then host-a's witness and `<state>/leases`, `<state>/admission`. Exit 0 and `epoch ended; remote witnesses
   removed`. Exit 1 `cleanup is incomplete`: the epoch is over; `leoctl epoch status` names what is left; `leoctl
   epoch clear-witness --host <host-a name>`.
5. Verify: `leoctl epoch status` is `none`, `witness absent` on host-a, `ls <state>/lock <state>/dfly2-lock` absent,
   `<state>/epoch` and `<state>/epoch-private` hold no `journal` (the journal's permanent lock files stay). `leoctl acquire --timeout 60 --duration 30 -- true` must refuse with 75.
6. With the current build, only the bootstrap commands of section 3 work until another begin. For a working
   coarse system, end and verify the epoch first, then install and sync the tree at git tag `coarse-lock-last`
   using that tree's instructions. Do not install it as a substitute for ending the epoch.

### 8.2 Unplanned: the state is not `committed`

`leoctl epoch status` (or `status --json`: `epoch.state`, `epoch.phase`, `epoch.detail`) says which row applies.
Lease work is refused (75) in damaged or pending states. Diagnostics and recovery commands remain available.

| State | What to do |
|---|---|
| `pending`, phase `intent` or `planned` (begin interrupted) | `leoctl epoch recover` (rolls back, keeps the remote witness), then `leoctl epoch clear-witness --host <host-a name>` (fences that host and removes the witness), then `epoch status` is `none` |
| `pending`, phase `ending` (end interrupted) | `leoctl epoch end --frozen --timeout 120` again (with the same `--rebooted` names if it was a recovery end); it resumes with fresh fences (`recover` refuses a managed ending and says so) |
| `committed` but `end` times out (75) | something holds the epoch: a lease (`status`), a segment holder or its users (`segments`, the `drain_waiting` hint pids: unverified, never a kill list), a detached descendant (`lease_queue`/`leases`), a check, GPU test or process holding host-b's timed or GPU lock or a grant record (`on the lock host, ... is held`), a fence that cannot be taken. Find it, stop **that** PID, retry. The epoch stays committed meanwhile (`docs/lease-recovery.md` section 5.5) |
| `lease_host` (no journal here, a witness stands on a host) | after a begin that rolled back, or an end that fenced but could not remove it: `leoctl epoch clear-witness --host <name>` |
| `committed`, a sync was interrupted (exit 75 `sync outcome uncertain`, or a scoped acquire refused after an install) | retry `leoctl acquire --timeout 300 --duration 300 --hosts all --timed exclusive -- leoctl sync` with the same local candidate and install nothing else first (section 13.6: the remote `<state>/install-pending` intent lets the next acquire use the new executable as an anchor only). If the candidate can no longer be proved, admissions refuse but `epoch end` and `epoch clear-witness` still fence while the anchor applet is reachable |
| `boot_changed` (host-b rebooted); `committed` or `pending ending` with an end refused `WrongAnchor` after host-a rebooted; host-a unreachable (ssh outage) | `docs/lease-recovery.md`: `leoctl epoch recover --rebooted <host-b name>`, `leoctl epoch end --frozen --timeout S --rebooted <host-a name>`, or the plain end once ssh is back. Each checks a measurement taken now and refuses (75, nothing changed) when it does not confirm the claim; an outage is never evidence. Reboot tests simulate the reboot |
| `lost`, `orphan`, `corrupt`, `roots_mismatch`, `unreadable`, a host that stays unreachable, a remote host rebuilt or replaced or whose lease directory or `lease.lock` was recreated, a rebind refused (`the reboot is not verified`), an older journal format (`corrupt`, naming format 2: end it with the build that began it), and a `leoctl` whose configured hosts differ from the journal's topology | **There is no tool path.** `leoctl epoch end` accepts only `committed` and `pending ending` with the recorded (or verifiably rebooted) anchors; `recover` accepts only a pending begin, a reboot of this host it can verify, and leftovers with no epoch. Damage, tampering, another machine or volume, and misconfiguration are not outages (the library can end a committed journal whose guards were tampered with, but `leoctl epoch end` does not offer it). Do not improvise: record `epoch status --json`, the journal and the guard entries (`ls -lO <state>/epoch <state>/epoch-private <state>/lock <state>/dfly2-lock`; `uchg` flags show), stop, and ask the owner of the deployment: the operations rules (`docs/ops.md` section 3) say never edit or remove the lock by hand |

Keep the journal, the witnesses, and the guards intact while investigating. Never clear flags or remove
entries by hand: an unreachable holder is not proof that it has exited.

## 9. Monitoring

During any epoch, every few minutes while work runs and after every command: `leoctl --json status` and `leoctl
epoch status`. Watch:

| Field / observation | Healthy | Act when |
|---|---|---|
| `epoch.state` | `committed` | anything else, at once: section 8.2 |
| `epoch.detail` | null | not null |
| `leases[].live` | `true` while a command runs, `false` shortly after | `null` (unreadable: `leases_error` says why); a `live: true` lease whose `pid` command ended (a descendant keeps it: find it by the owner's `purpose`/`pid`); `error` set |
| `leases_error`, `lease_queue_error` | null | set: the lists may be incomplete; nothing was concluded from them |
| `lease_queue[]` | empty, or a few seconds old (`seq`, `hosts`, `timed`, `live`) | the same `seq` for more than a minute: someone holds a conflicting lease or a check/GPU test; read the live owner in `leases[]` |
| `timed_lock.may_hold` | checks or a timed grant | a surviving child or a holder waiting for a lease: inspect its command and ticket (section 13.5) |
| `segments[]` | after a hold: both hosts, same `generation`, `live: true`, `error` null; none otherwise | different generations, `live: false` with a generation (a dead holder: a stale advertisement; the next fill reclaims it), `error` set (unreadable is never "none") |
| owner files `<state>/leases/*.json` | match live leases | files whose lease `live` is `false` for long: swept by the next scoped acquire; a held record that does not read keeps its owner |
| anchors' ssh (`pgrep -lf lease-anchor` on host-a, ssh clients on host-b) | one per remote host per live lease, gone with it | an anchor with no lease: a half-open link (fails closed, keep-alives end it within about 45 s); never kill it by pattern: find the `ssh` client PID of your session and stop that |
| `lease-hold` on host-a | one while a segment is held | more than one, or one with no generation |
| wired / available memory | `tools/mem-sample.py` available at or above 24 GB on both hosts | below 24 GB: stop the fill or the run; a fill has no reservation |
| `leoctl epoch status` witnesses | `host-a`: `present`; `unreadable` is not absent | `unreadable`/`absent` while committed: the epoch has no remote witness; do not begin or end anything; section 8.2 |
| GPU test waiters | none | a worktree's GPU test waiting on `<state>/gpu.lock` behind a serving lease: expected, see section 13.4 |

Also look at: `<state>/runs/*` for each run, the holder logs `holder-lo.jsonl` and `holder-hi.jsonl` of a hold (events
`drain_waiting` and its hint pids appear after 30 s of a drain that users do not leave), and `leoctl quiet status`
before and after any timed run (throttled numbers are labelled as such).

## 10. Admission

`leo_lock::Admission` (`src/admission.rs`, `src/queue.rs`, `src/authority.rs`) admits a request (`Scope`: hosts and
timed mode, shm none) against a committed epoch and returns a `Grant`. Roots are explicit (`AdmissionRoots`): the
epoch's `Roots`, an existing admission directory, the timed lock file (its gate is `<timed lock>.gate`), one GPU lock
file per host (1 to 32; tests use two, with host 1 the lock host) and the lock host's index. Paths are plain, absolute
UTF-8, pairwise distinct, not inside one another, and not inside the journal or private directory. Nothing here reads
XDG or configuration; the commands of section 13 build the roots from the state dir and leo.toml.

Layout, all in the given roots:

| Path | What |
|---|---|
| `<journal dir>/journal.lock` | the epoch's own lock: a grant holds it shared for its whole life |
| `<journal dir>/journal.gate` | held exclusively by a drain (`Epoch::lock_draining`); admission probes it shared |
| `<admission dir>/queue.lock` | the queue mutex, held for milliseconds, never while waiting |
| `<admission dir>/queue/t.<seq>` | one ticket per waiting request, locked exclusively by its owner (0600) |
| `<admission dir>/grants/<grant id>` | the grant record: JSON, at most 4 KiB, 0600, locked exclusively by the grant |
| `<timed lock>`, `<timed lock>.gate` | the existing timed protocol, opened as the check and test tools open them |
| `<gpu lock of host h>` | one exclusive lock per host |
| `<admission dir>/segment/<h>/` | host `h`'s resident segment (section 12); never created or touched by a request with shm none |

The subdirectories are made 0700 on first use. A symbolic link is refused (`O_NOFOLLOW`) at `queue/`, `grants/`,
`queue.lock`, `journal.lock` (which the epoch opens the same way) and `journal.gate`; the timed and GPU lock files
are opened as the check and test tools open them (`gpu::open`), which follows links. Nothing is created when a request is
refused before it enqueues.

Algorithm of `admit(scope, deadline, stop)`:

1. Refuse at once, touching nothing: a scope that uses a segment through `admit` (`Unsupported`: it needs
   `admit_segment`, section 12), a host outside the roots (`InvalidScope`), a process with `LEO_LEASE` set
   (`NestedAdmission`: it would wait for its own GPU).
2. Epoch, under exclusion: a pending drain (the gate is held) is `TransitionPending`; take `journal.lock` shared
   without waiting (`TransitionInProgress` when begin, end or recover holds it; no lock file at all is `NoEpoch`);
   require a committed epoch of this boot with both guards intact (`NotCommitted(status)`), managed and bound to
   exactly these roots (`Unbound`: a guard-only epoch, other roots, or an `Admission` whose epoch is not its roots'
   epoch, the last refused before any lock is taken). The shared lock is kept by the grant, so `end` cannot slip in between this decision and the grant, which `status()` alone cannot promise.
3. Under the queue mutex: sweep dead tickets, temporaries and unheld grant records, then publish the ticket with the
   next sequence number (highest present plus one, dead ones included).
4. Wait, polling (rates below): a drain that starts meanwhile cancels the request (`TransitionPending`). A request may
   take its locks only when no earlier live ticket conflicts with it (`Scope::compatible`); a live ticket that cannot
   be parsed conflicts with everything. At the head it first takes the timed gate exclusively and keeps it (timed
   exclusive only; new checks then queue behind it), then tries all locks without
   waiting, all or nothing: the timed lock, then the GPU locks ascending. A busy lock drops what the try took.
   `stop()` gives `Stopped`, the deadline gives `Timeout { waiting_for }`.
5. Under the mutex again: write the grant record (temporary file, locked, renamed), remove the ticket. The grant
   holds the record, the shared epoch lock, the timed lock and its GPU locks; no gate, ticket or mutex outlives
   `admit`.

**One peer try for a running check.** A routine check beside resident weights already excludes timed work.
The internal check executable may make one nonblocking request for the other GPU, timed none, no segment use,
with proof of the inherited exclusive check lock and shared timed lock. It does not acquire the timed gate again.
Only the first live ticket that conflicts on that GPU matters. If it is timed-exclusive it cannot proceed while
this check holds timed shared; later tickets cannot take this GPU before it either. The check may try the GPU in
that case or with no conflict. An unreadable ticket or any other first conflict (including a one-of candidate)
prevents the try. A timed request only for the build host does not let the check pass a waiting peer request.
No other request gets this exception. The check neither waits for a turn nor tries a second time; the gate still
stops new checks. See [check performance, §1](check-performance.md#1-what-the-check-does-now) for settlement.

Lock order of one request (each step holds the lock or makes a try that does not wait, and none waits while holding a
later lock): `journal.gate` (probe) and `journal.lock` (shared), `queue.lock`, own ticket, timed gate, timed lock,
GPU locks ascending, grant record. Timed comes before every GPU, as `acquire` does. With remote hosts (section 11)
the remote GPUs are tried last, through their anchors; every lock after the ticket is a try that does not wait,
taken all or nothing, so their order cannot form a cycle and the design's blocking order (host-a GPU before the
timed lock) does not apply.

Fairness. Apart from that try, among requests that conflict, arrival order wins: a request needing both hosts is not starved by later
single-host requests, and requests on disjoint hosts pass each other (no head-of-line blocking between them). A
waiter that dies leaves the queue at once, because its ticket's lock goes with its process; the file is swept by the
next admission. What bypasses the queue: checks (`timed-lock.pl`) and unleased GPU tests take their locks
without a ticket and so delay, and by overlapping can starve, a request that needs the timed lock or a GPU, as they
delay each other. The guarantee is liveness of the queue, not of a request against legacy clients.

Poll rate. A request at the head, waiting only for a lease or a lock, polls every 20 ms. While an earlier live ticket
conflicts with it (for a one-of request: with every candidate), it cannot be next and polls at random intervals of
250 to 500 ms. Each poll walks the tickets from the lowest number and stops at the first conflict; nothing is kept
between polls, so a ticket that leaves or dies uncovers the next one. Behind another ticket, a stop or a drain is
therefore noticed within 500 ms. So is the request's own turn: a lease that outlasts one interval delays the next
grant by nothing extra, a shorter one by up to 500 ms. No sleep passes the deadline.

A one-of GPU request (`--any-host`) queues once. Its ticket names the union of its candidates, in the existing
format: younger overlapping requests wait behind it even if it eventually takes another host. It tries each
candidate as a singleton and cannot pass an earlier live ticket that conflicts with that candidate. In particular,
an earlier all-host ticket blocks every candidate. The grant records only the chosen singleton. Remote candidates
use a singleton anchor handshake, so the grant and anchor formats are also unchanged.

Cancellation is bounded. A request that times out, is stopped, refused or interrupted closes its ticket descriptor
first, which alone removes it from the queue; it unlinks the file only if the mutex is free (else the next sweep does)
and never waits for it past the deadline. Everything it took is released: there is no partial grant.

Epoch interaction. A grant, a queued waiter and every child that inherited the descriptor hold `journal.lock` shared,
so `Epoch::lock()` (begin, recover, end) is `Busy` while any of them lives, and so is a copy of the descriptor in
flight on a socket (`SCM_RIGHTS`) until the receiver closes it. `Epoch::lock_draining(deadline, stop)` waits for
them: it holds `journal.gate` while it polls the lock, so new requests and queued waiters are turned away
(`TransitionPending`) and the drain is not starved; on timeout or stop it holds nothing. The grant's launcher may die:
children that inherited the descriptors keep the lease, and the record is removed by the last holder that closes it
through `Grant`'s drop, or swept by the next admission when the last holder was a bare child.

Children. The grant's own descriptors are numbered above 173 (moved there when the grant is made), so handing them to
a child at the fixed numbers never overwrites one with another, whatever the parent has open; the first
`inherit_into` also fills the free numbers of the range 100 to 173 with placeholders, so the standard library's
close-on-exec error pipe of `spawn` cannot land on a number a descriptor is placed at. `Grant::inherit_into(cmd)` hands the record at descriptor 100, the epoch lock at 101, the timed lock at 102
(when held), host `h`'s GPU lock at `110 + h` and, for an attach, host `h`'s segment users lock at `142 + h` (`h`
below 32), all close-on-exec in the parent, and sets `LEO_LEASE=<grant id>`.
No gate, ticket or mutex is ever passed. The legacy markers are exported only where they are true:
`LEO_TIMED_LOCK=held` when the grant holds the timed lock (shared or exclusive), `LEO_GPU_LOCK=held` only for the
legacy footprint (every host with timed exclusive); otherwise both are removed from the child's environment.

Authority (`verify`). `LEO_LEASE` and an inode number alone prove nothing. `verify` reads the record through
descriptor 100 and requires: the descriptor is the file at `grants/<id>` and the one the record names, and it holds the
record's exclusive lock (`holds_exclusive`); descriptor 101 is `journal.lock`, locked by someone, and the journal read
now is the committed epoch with the recorded id and boot (`StaleEpoch` otherwise); for every GPU in the record, and
for the timed lock when exclusive, the descriptor is the recorded file at the configured path and holds the exclusive
lock; a grant with a segment checks the segment lock of every local host the same way (section 12). The epoch lock and a shared timed lock are checked by `holds_shared`: the lock is held by someone (a fresh
description cannot take it exclusively) and the shared lock requested on the descriptor itself succeeds (asking in the
held mode changes nothing, an exclusive holder makes it fail; never asked of a lock held exclusively, which it would
downgrade). A fresh descriptor numbered as the epoch lock therefore passes while shared holders exist, and then
genuinely holds a shared lock, keeping the epoch busy until it closes. `verify` proves lock ownership and the epoch
binding, not passage through the admission queue. `holds_exclusive` opens the file afresh and tries the exclusive lock: getting it
means the lock was free, so the descriptor does not hold it (the probe is released); otherwise it asks for the same
exclusive lock on the descriptor itself, which succeeds only when that open file description is the holder (locking
again in the held mode changes nothing; measured by two tests) and never unlocks. Residual: a fresh open racing the
real holder's last close can find the lock free, and the lock then genuinely belongs to the checking process; a
description holding the only shared lock would be upgraded by the same call.

Nested work (`nested`). Not under a lease: ordinary check or GPU-test locking (section 13.4). Under a lease the grant is verified first and any failure is
`Refused`. A check under a grant without the timed lock is refused (it would take the timed lock after the GPU); with
the timed lock it is nested and takes nothing. A GPU test on a host the grant holds is nested (the `<gpu>.run` lock);
on another host it is refused. `tools/timed-lock.pl` refuses before taking anything when `LEO_LEASE` is set and
`LEO_TIMED_LOCK` is not `held` (message: a check under a lease needs the lease's timed lock); with the marker it
still asks `leoctl lease verify --check PATH` (section 13.4) and refuses when that fails or there is no leoctl, so
the marker alone never nests a check. Without `LEO_LEASE` the wrapper uses the machine timed lock (or a proven no-epoch nested check).

Unsupported, refused or absent here: segments through `admit` (`Unsupported`; use `admit_segment`, section 12) and a
remote host through `admit` (`Unsupported`; it needs `admit_remote` and an anchor, section 11). Scoped `sync` and the
serve yield are commands over the same admission (sections 13.6, 13.7).
Old-tree checks and GPU tests under a narrow grant get no marker (or none that is true) and wait for their own lease,
which is fail-safe.

Residual risks: checks and GPU tests can bypass the queue (above); a timed-exclusive request at the head holds `<timed lock>.gate`
while it waits for a GPU, which stalls new checks for that time; the probe race of `holds_exclusive`; grant records and tickets are
not fsynced (flocks do not survive a reboot either); the admission files' directory is trusted to be private to the
user (0700, no symbolic links followed, but another user able to write there could fill the queue); a copy of a
descriptor held briefly by a concurrent `fork` delays a lock's release until the child's `exec` (tests wait for it,
bounded); measured on scratch directories of one Mac only, 2026-12-13.

## 11. Remote hosts

A host whose GPU lock lives on another machine (`HostLock::Remote` in `AdmissionRoots::with_hosts`; the lock host
is always local) is reached through an anchor there. Code: `src/wire.rs` (protocol), `src/anchor.rs` (anchor and
fence), `src/lease_exec.rs` (`claim`, `verify_remote`), `src/broker.rs` (`AnchorLink`, `end_epoch`), and the
remote parts of `src/admission.rs`. The commands of section 13 run it under a committed epoch;
the tests simulate host-a with its own scratch root on one Mac.

The admitting process, or broker, owns one fresh anchor link for each remote host in the grant.
The anchor holds its host's locks. Only a local Unix socket can pass those descriptors to
`lease-exec`; SSH carries framed messages, not file descriptors.

Layout on the remote host, under its lease directory (directories 0700, made on first use):

| Path | What |
|---|---|
| `lease.lock` | the host's lease fence: the anchor, every claimant and every descendant hold it shared; the fence takes it exclusively. Made only by `Identify` (`AnchorRoots::identify`), before begin; `Hello`, `Fence` and `Measure` never make it, so a missing one is `WrongAnchor` |
| `grants/<lease id>` | the host's record of the lease: JSON (`version` 1, unchanged by the frames' version 2; lease, epoch, host, the lease's hosts and timed mode, its own identity, the lease lock and GPU lock identities), at most 4 KiB, 0600, locked exclusively by the anchor and every holder |
| `sock/<lease id>` | the anchor's claim socket; its path must fit a Unix socket address (103 bytes on macOS), checked by `AnchorRoots::new` |
| `segment/` | the host's resident segment (section 12): `state.lock`, `users.lock`, `ad`, `sock/<generation>`; made by the first fill only |
| the host's GPU lock file | as the legacy tools open it |

Protocol (`src/wire.rs`): frames of a 4-byte big-endian length and a JSON body of at most 4 KiB, `{"v":2,"m":...}`;
unknown fields, a missing field, another version, a longer frame or a stream ending inside one are refused. Reads are
exact and unbuffered, so the descriptor message after a frame on the Unix socket keeps its own `recvmsg`. The anchor identity includes machine and volume fingerprints. Both hosts must speak the recorded wire protocol;
end the epoch before a wire change, not for a sync of compatible builds.

Anchor identity (`AnchorId`). What an anchor measures of itself: its host index, this machine's boot session
(`kern.bootsessionuuid`), the fingerprints of the machine's hardware UUID and of the lease directory's volume UUID
(SHA-256 of a label and the UUID, never the UUID itself), its lease directory and GPU lock paths, and the device and
inode of the lease directory and of `lease.lock`. Before begin the front end asks each remote host's anchor
(`Identify`, `AnchorLink::identify`) and a managed epoch's journal records the answers (section 5). Every `Hello` and
`Fence` names the recorded identity of its host; the anchor pins the lease directory by a descriptor, opens the
existing `lease.lock` through it (never making one), measures itself with the identities of those very descriptors
and, before it creates, locks beyond that descriptor or sweeps anything, refuses any difference (`WrongAnchor`). Once
it holds `lease.lock` (shared for `Hello`, exclusively for `Fence`) it checks that the lease directory's name still
names the pinned directory and `lease.lock` the locked file, else `WrongAnchor`: a fence delayed between its
measurement and its lock across the directory's retirement and a successor's begin acts on nothing; a fence sweeps
only through the pinned directory (`openat`/`unlinkat`). So a link that reaches another machine or volume, a rebooted
host (another boot session), another or a recreated lease directory, a replaced `lease.lock` or changed paths neither
admits nor fences: a fence there would prove another lock file empty than the one the epoch's remote holders hold.
Two hosts of one topology may not have measured the same lease directory or lease lock in one boot. The GPU lock and
segment files are bound by path only: like the lock host's, they are trusted not to be replaced while an epoch
stands. After a reboot of that host only an end may use a new measurement (`Measure`, `AnchorLink::measure_by`, which
makes nothing), and only one that is the recorded identity in a new boot (`AnchorId::reboot_of`: same host, machine,
volume, both paths and both inode numbers; the boot differs, device numbers may).

Trust boundary. The identity is a measurement reported by the process at the other end of the link, not a
credential: a process of this user that wanted to could replay one. What authenticates the peer is the transport (in
production, ssh in batch mode to the configured address with a pinned host key; tests use loopback TCP). The
binding catches configuration drift and accidents (a host index mapped to another address, changed paths, a lease
directory recreated, a reboot), not an adversary of the same user, who is outside the model as on the lock host.

The broker identifies the anchor for begin, uses `Hello`, `Try` and `Grant` for admission, and sends
`Offer` or `Cancel` for handoffs. For end, `Fence` identifies the recorded anchor and holds it until
`Release`; `Measure` supplies a fresh identity without creating files. See `wire.rs` for the full frame schema.

Handoff:

1. `Grant::offer(host, claim_within)` makes a token of 32 random bytes and sends only its SHA-256 to the anchor; the
   capability (lease, epoch, host, token) goes to one `lease-exec` process as a JSON line on its standard input,
   never in its arguments.
2. `lease-exec` connects to `sock/<lease id>` (none, or nobody listening: no offer), checks that the peer is the
   same user, and sends the claim.
3. The anchor checks the peer's user, then the lease, epoch and host (a mismatch is refused and consumes nothing),
   then finds a pending offer with the token's hash that has not expired. For an attach it proves the generation live
   again first (after its drain began: `Refused{SegmentGone}`, the offer stays until it expires). It consumes the
   offer before it sends anything, so a token is good for one claim, and sends the record, the lease lock, the GPU
   lock and, with a segment, its lock (an attach's users lock, a fill's state lock) in one message.
4. `lease-exec` moves them above the children's numbers, proves them (`verify_remote`: the record is the file at
   `grants/<lease id>` and the descriptor holds its exclusive lock, names this host and the capability's epoch; the
   lease lock descriptor is the recorded file and holds it shared; the GPU descriptor is the recorded file at the
   configured path and holds it exclusively; the segment descriptor, when there is one, is the recorded file and holds
   its lock, and an attach's generation is live under it, else `SegmentGone`), and acknowledges.
5. The anchor answers `Go` and reports `Acked`; with no acknowledgement within 2 s it reports `Unconfirmed`.
   `claim` returns only after `Go`; without it (the anchor ended, the link broke) it closes everything and fails, and
   the command never runs (the process tests' `lease-exec` exits 75 then, the transition code of section 3). The
   command (`Claimed::command`, then spawned and supervised by `leo lease-exec`, section 13.2) holds the record at
   100, the lease lock at 101, the GPU lock at `110 + host` and an attach's users lock at `142 + host`, with
   `LEO_LEASE=<lease id>` and without `LEO_TIMED_LOCK`/`LEO_GPU_LOCK`.

Claims and requests are handled one at a time, so a cancel either withdraws the offer or finds it claimed (and then
the claim's event came first). `Grant::wait_handoff` and `Grant::cancel` give `Acked`, `Expired`, `Cancelled` or
`Unknown`; `Unknown` covers a failed link, no outcome in time and `Unconfirmed`. Nothing is ever reported
released: whether the remote lock is held stays a fact of that host's kernel, which the next anchor's `Try` and the
end's fence find out.

Lock order with a remote host:

| # | Where | Lock | Kind |
|---|---|---|---|
| 1 | lock host | `journal.gate` probe, `journal.lock` shared | try; kept by the grant |
| 2 | remote | `lease.lock` shared | try at `Hello`; held by the anchor for its life |
| 3 | lock host | `queue.lock`, own ticket | as in section 10 |
| 4 | lock host | timed gate (timed exclusive), timed lock | try |
| 5 | lock host | local GPU locks ascending | try |
| 6 | remote | remote GPU locks ascending | try through `Try` |
| 6 | remote | an attach's users lock, shared, with the generation proved live | try through `Try`, with the GPU |
| 7 | lock host | grant record | as in section 10 |
| 8 | remote | remote record | written at `Grant` |

A fill adds, before step 3 and holding only the epoch lock (and each anchor its lease lock), polled tries of every
host's segment `state.lock` then `users.lock` exclusively (local ones directly, remote ones through `TrySegment`),
all or nothing, then a commit round that keeps the state locks (section 12.3); an attach adds the local users lock
(shared, with the generation proved live) after step 5. The only wait of the protocol that holds a lock other than
the epoch's is a draining holder's, which holds `state.lock` and its lease lock while it waits for `users.lock`.

Steps 4 to 6 are tries taken all or nothing at each attempt: a busy lock drops what the attempt took (remote GPUs
through `Drop`), so nothing waits while it holds any of them. Remote tries come last and are skipped while a local
lock is busy. The queue stays on the lock host and covers remote hosts like local ones: FIFO order among conflicting
requests and disjoint concurrency are unchanged.

What a host's part of a lease is. It lives as long as some process on that host holds it. If the broker dies
before any claim, the remote part ends with the anchor (its link ends) while the lock host's children keep theirs.
After a claim, the remote part outlives the broker, the anchor and the lock host's record. The anchor ends its own
part on `Done`, the end of its link or any failure: pending offers go, the socket is unlinked, its own descriptors
close, and the record is removed when no holder keeps it. Nothing is concluded from a link's end.

Epoch end with remote hosts (`end_epoch(admission, deadline, stop, fences)`, one fence link per remote host the
journal records; `end_epoch_rebooted(.., rebooted)` after remote reboots, below):

0. Before anything is drained or fenced: the `Admission`'s epoch must be over its roots' epoch roots, the journal
   managed, committed or ending, its topology equal to the admission roots (`Unbound` otherwise: a guard-only epoch,
   fewer or other hosts, a remote host made local, another admission directory...), and the fences exactly one per
   recorded remote host (a missing one is `no fence`).
1. `Epoch::lock_draining`: the drain gate, then `journal.lock` exclusively. No broker remains (each holds
   `journal.lock` shared from the start of its admission until its grant ends), and none can start. The journal is
   read again and must be the same epoch with the same topology. Then the lock host is fenced in the documented lock
   order: the timed lock's gate and the timed lock, then each local GPU lock, then each one's nested GPU-test lock
   (`<gpu lock>.run`, held by a GPU test under a lease for its whole process), exclusively and each waited for until
   the deadline, then every grant record proved unheld (a held one is waited for until the deadline); one still busy
   at the deadline is `LocalBusy` (a check, a GPU test, or a detached process that kept only that descriptor). Then
   each local host's segment is fenced (section 12.5): its locks are tried once, and a busy one is `SegmentBusy` at
   once. Either leaves the epoch as it was. A lock file that does not exist is free and is not made; one that is not a
   regular file (a FIFO, a link), opened without blocking and without following a link, is unreadable evidence and
   refuses at once (`LocalBusy`, "cannot be read").
2. For each remote host ascending, a fresh anchor whose first request is `Fence` (naming that host and its recorded
   identity; an anchor of another host or another measured identity refuses) waits until it can take `lease.lock`
   exclusively, checks that the lease directory's name still names the directory it pinned (else `WrongAnchor`), then
   takes the GPU lock and its nested GPU-test lock exclusively, at once (busy: the GPU is held without the lease lock,
   a descendant that closed 101, a GPU test, or a foreign user; a missing nested lock is free), then the segment's
   state and users locks exclusively, at once (busy: a process that kept one without the lease lock), requires every
   record unheld and readable (a held record is busy at once; one that is not a regular file is unreadable evidence,
   busy, never removed), removes the records and sockets and the segment's advertisement and sockets through the
   pinned directory, answers `Fenced` and holds every lock.
3. The epoch's end (writing `Ending` when committed, resuming when ending), then `Release` to the fences.

A missing, busy, misrouted, unreachable, wrongly measured or failing fence before step 3 leaves the epoch committed
(or ending); the fences already taken are released when their links end. Why the fence is a proof: new remote
holders come only from a live broker (`Hello`, `Try`, `Grant` and `Offer` all come from one) or from a live anchor (a
claim), and a live anchor holds `lease.lock` shared. With the journal lock held no broker exists, so the remote holders can only decrease; the
exclusive `lease.lock` then proves that no anchor, pending offer, descriptor in flight (a descriptor in a socket's
buffer keeps its lock) or remote descendant holding 101 is left, and none can appear until the end returns. The
fences stay held until then. One frame of a broker that already died can still arrive late: a delayed `Hello` starts
an anchor that is refused (`Fenced`) or, before the fence, holds only `lease.lock` until its link ends; it never
gets the GPU lock (no live broker sends `Try`), and the fence waits for it like any other holder. An end killed
after `Ending` is written is resumed only by `end_epoch` again, with fresh fences: `Locked::recover` and
`Locked::end` refuse it (`NeedsFences`). Fresh fences rather than trust in the earlier ones: those ended with the
killed process, and nothing on the lock host can tell whether a remote host changed since (a reboot, a recreated
lease directory); an ending epoch admits nobody, so the fence finds the remote hosts no fuller than the killed end
left them.

`end_epoch_rebooted(admission, deadline, stop, fences, rebooted)`: `rebooted` holds, for each remote host that
rebooted since begin (at most one each), what its anchor measures now over a fresh link (`AnchorLink::measure_by`).
Each must be a remote host of the topology and its recorded identity in a new boot (`AnchorId::reboot_of`), checked
before the drain and again under it (a refusal is `Remote` for that host, nothing drained or changed); that host's
fence is sent the measurement, so the fence anchor's own measurement refuses a further reboot or another machine.
Every other host is fenced as recorded. `end_epoch` is `end_epoch_rebooted` with none.

Assumptions:

- Each remote host's lease directory and GPU lock file are private to the user, as on the lock host; a peer of
  another user on the claim socket is refused, but the directory is trusted.
- The broker connects one fresh anchor per lease and remote host, and one fresh fence per end; lease ids are never
  reused (`Exists` refuses a repeat).
- A remote holder cannot check that its epoch is still the committed one (the remote host has no journal);
  `verify_remote` proves the record's binding to lease, epoch and host, and the end's fence guarantees that no
  remote holder outlives its epoch.
- Every remote holder keeps descriptor 101 with its GPU descriptor; one that closes 101 and keeps the GPU makes
  the fence fail closed (busy GPU), as does a foreign holder of the GPU lock.
- The 2026-12-15 trial exercised the link on two Macs over real ssh. Network failures were tested only with a
  closed or half-open TCP connection on one Mac (2026-12-13).

A check nested under a remote lease is unsupported. See section 16 for link failures and recovery limits.

## 12. Segments

A host's resident weight segment, its attachers and its generations, as a library: `src/segment.rs` (per-host
objects, advertisement, handshake, `ResidentPart`, drain, reclaim), `src/admission.rs` (`Admission::admit_segment`,
`admit_segment_remote`, `Grant::into_residents`), `src/anchor.rs` and `src/lease_exec.rs` (remote hosts,
`Claimed::into_resident`), `src/broker.rs` (`end_epoch`) and `src/authority.rs`. The segment's memory is not part of
it: `leo-lock` holds locks and files only. Its callers are the holder (`leo-shm/src/scoped.rs`, run by `leoctl hold`
and `leo lease-hold`), the clients (`leo_weights::open_leased`, the rank's entry) and the commands of section 12.7.
The library's own tests run in scratch directories; the remote host is simulated on one Mac.

Requests, in `Shm` mode of a `Scope` (`none` never touches a segment file):

| Request (`SegmentRequest`) | Scope | Result |
|---|---|---|
| `Attach{generation}` | `Shm::Attach`, any hosts, any timed mode | a grant whose children hold the segment's users lock shared |
| `Fill{key}` | `Shm::Fill`, every host, timed exclusive | a grant that becomes the new generation's `ResidentPart`s |
| `Replace{generation, key}` | as `Fill` | `Fill` after asking `generation`'s holders to release |

`Admission::admit_segment(scope, req, deadline, stop)` is for local hosts, `admit_segment_remote(.., links)` with one
`AnchorLink` per remote host. `admit` and `admit_remote` keep refusing a scope that uses a segment (`Unsupported`).
Refusals: `NoSegment(why)` (an attach finds no advertisement of that generation for the committed epoch covering its
hosts, before it enqueues), `SegmentGone{generation}` (not live at the head), `Resident{generation, key}` (a fill finds
a live generation: attach, or replace), `Replaced{generation}` (a replace finds another live generation than its own),
and the existing `InvalidScope`, `Timeout{waiting_for}`, `Stopped`.

### 12.1 Objects, per host

A host's segment directory is fixed by the roots, never chosen per call: `<admission dir>/segment/<host index>` on the
lock host (and on local test hosts), `<lease dir>/segment` on a remote host. Directories are 0700 and made by the first
fill (its first try makes `segment/`, the host's directory and `sock/`, and so a fill that is refused or times out
can leave them; no symbolic link is followed). A request with shm none, an attach, `read_advert` and an epoch end
never create one. A socket path must fit a Unix socket address (103 bytes; checked when the roots are built).
`AdmissionRoots::segment(host)`, `AnchorRoots::segment()` and the `SegmentRoots` getters (`dir`, `state_lock`,
`users_lock`, `ad_path`, `sock_dir`, `sock_path`) are public, so a holder or a client built on the library finds the
same files.

| Path | What |
|---|---|
| `state.lock` | flock, exclusive: the generation's part holder on this host, from the fill to the reclaim. Only ever tried, never waited for |
| `users.lock` | flock, shared: every attached grant, claimant and descendant (inherited); exclusive: a fill's proof (momentary), a draining holder (waits), an epoch end |
| `ad` | the advertisement, JSON, at most 4 KiB, 0600, written by temp file and rename by the part holder once it is ready, removed when it starts to drain |
| `sock/<generation>` | the part holder's handshake socket |

The advertisement (`Advert`, unknown fields refused, version 1): `generation` (32 hex digits, a random id never
reused), `epoch` (the committed epoch it was filled under), `host`, `hosts` (the hosts the generation covers), `key`
(64 hex digits, what the segment holds: opaque here), the device and inode of `state.lock` and of `users.lock`, and
`since`. A malformed advertisement, or a symbolic link at its name, is `Invalid`: an attach refuses it, a fill treats
it as stale.

Generation binding. The generation names the advertisement, the socket path and the handshake, a release request, the
grant record (`generation`), the remote record and the anchor's `Hello`, so a request for one generation reaches no
other: a late release for an old generation cannot touch its successor.

### 12.2 Attach

Before it enqueues, an attach checks that every host of its scope has a segment directory and advertises its
generation for the committed epoch with `hosts` covering the scope (a remote host's anchor checks at `Hello`); else
`NoSegment`, touching nothing. A single-host attach of a generation advertised on that host is allowed. At the head,
inside the all-or-nothing try (after the timed lock and the local GPU locks, before the remote ones), for each local
host ascending:

1. try `users.lock` shared (a draining holder or a proof holds it exclusively: wait);
2. re-read the advertisement: it still names the generation and the epoch, its recorded `users.lock` is the file just
   locked and the file at the name, and its recorded `state.lock` is the file at the name (`check_advert`; it does
   not probe whether `state.lock` is held, since a probe takes a free lock for a moment and would make a fill's try
   see a holder that is not there: the next step proves it);
3. a live handshake on `sock/<generation>`: connect (same user), `Hello{generation, epoch, host}`,
   `Ready{generation, epoch, host}`. Only a `ResidentPart` answers, and a part holds `state.lock` from its creation
   until its listener is gone. A process that only looks (a fill's residency check, a `verify`) sends `Probe` instead,
   answered the same and not recorded as a peer (section 12.4).

A remote host's anchor does the same at `Try`, and again before it consumes an offer at a claim, and `lease-exec`
again before it acknowledges. Anything failing is `SegmentGone` (an anchor: `Gone`), everything is dropped, and the
request is never bound to another generation.

Why it is safe, per host. The holder removes the advertisement and closes its listener before it asks for
`users.lock` exclusively (section 12.4). An attacher that holds the shared lock and then still sees the generation and gets
`Ready` took its lock before the holder's wait began, so the holder waits for it. One that comes later finds no
advertisement or no listener, fails, and lets its lock go. A holder that dies frees `state.lock`; the advertisement
stays (stale), the handshake fails, and the attach is `SegmentGone`.

Holding the users lock is ownership, not attachment. `verify` of an attach record (and `verify_remote` for a remote
host) checks the lock like any other (`holds_shared`) and, under it, the same advertisement and live handshake; no
live generation is `SegmentGone` (`NotVerified` at a claim). The interleaving that makes this necessary is a test: a
fresh descriptor numbered as the slot while the draining holder holds the users lock exclusively is refused; after the
holder reclaimed and closed, a fresh description that takes a shared lock holds it, which the lock check alone cannot
tell from an inherited one, and only the missing generation refuses it. `Authority` reports the segment mode, the
generation and `shm_held`: the hosts whose lock this process's own descriptor holds and whose generation was live.
A remote host is never in it: a broker's record, which holds a remote host's part only through its anchor, never
proves remote attachment. A remote host counts after a claim there, proved by the claimant (`RemoteAuthority`), and
only then. The anchor ends with its link: a broker that loses it after `Granted` and before any claim holds no
remote lock, and the generation can drain and be replaced.

### 12.3 Fill and replace

A fill covers every host with the timed lock exclusive; its new generation is a fresh random id. It first polls (every
20 ms, until the deadline or `stop`), holding only the epoch lock (and each anchor its lease lock), for every host's
segment locks, all or nothing per attempt, ascending (remote hosts through `TrySegment`, rolled back by
`DropSegment`):

1. try `state.lock` exclusively, then `users.lock` exclusively. A busy `state.lock` whose advertised generation
   answers its handshake is a live generation: `Resident` for a fill, `Replaced` for a replace of another one; any
   other busy state lock (a fill in progress, a holder that is draining or has not published) is waited for. A free
   state lock with `users.lock` held (a dead holder's users) is waited for too (`Timeout`, naming the segment users
   of the host).
2. A replace asks the old generation's holders to release (`request_release` on `sock/<generation>`, remote hosts
   through `ReleaseSegment{host, generation}` on the replace's own links) at every poll, so a holder that publishes
   late still gets the request.
3. With both locks on every host, a commit round: each local host removes a dead generation's files (the
   advertisement and every socket) under both locks, closes `users.lock` and keeps `state.lock`; a remote host does
   the same on `CommitSegment`. No user can validate in between: no live holder exists while the state lock is held,
   and the proof of the users lock is complete when it is taken. A stale advertisement that records other lock files
   than the ones at the names now (one was replaced since) is not reclaimed: the locks held prove nothing about that
   generation's holder and users, who may still hold the old files, so the fill fails closed (`Unusable`; a remote
   host refuses the commit).

Only then does the request enqueue and take the timed lock and every GPU as usual, so the long waits for an old
generation stay out of the queue's head and an older queued attach never waits for a users lock a queued fill holds.
The grant holds the epoch lock, the timed lock, the GPU locks, its record and `state.lock` of every local host
(record role `shm-state`). A fill grant runs no command: `inherit_into` refuses it (`Unsupported`), and `leases()`
leaves its state locks out; a child would keep the timed and GPU locks past `into_residents`, and could not `verify`
without the state lock.

`Grant::into_residents` consumes the grant, closes the record, the timed lock and the GPU locks and returns one
`ResidentPart` per local host (ascending), once and only there; a remote host's part comes from its one claim
(`Claimed::into_resident`). With remote hosts, call `into_residents` only after every remote host's part was claimed
and acknowledged (`wait_handoff` says `Acked`): dropping the grant ends its anchors and any offer not yet claimed, and
that host then gets no part (its state lock goes with the anchor). There is no constructor from inherited
descriptors. A fill's part of a remote host is
offered at most once (`Refused{Handed}` for a second `Offer`), and the offer is consumed before the descriptors are
sent, so a lost acknowledgement stays consumed and a replayed claim is refused. The anchor keeps its own copy of the
state lock until its link ends, that is until the broker's grant ends: while the broker's grant lives, the host's
state lock stays held even after the claimant's part drained and was reclaimed.

A part is made once, publishes once (`publish`: bind `sock/<generation>`, then write the advertisement; a second call,
or one after a drain began, is refused) and holds its lease lock (the epoch's, or the remote `lease.lock`) and
`state.lock`. The part holds no GPU and no timed lock: jobs without a segment run on every host beside it. An attach grant, on the
other hand, is an ordinary grant of its hosts: it holds their GPUs (and its timed lock) for its life, so it excludes
other jobs on those hosts as any grant does, while any number of attachers' users locks share.

### 12.4 Drain

```
Serving --(Release{generation} | stop | caller)--> StopNew: remove the advertisement, close and remove the listener
  --> Draining: poll users.lock exclusively every 20 ms (its identity must equal the advertisement's)
        deadline passes: on_deadline(pids of the peers that attached through a handshake), once; keep waiting
        stop(): Abandoned (the part's locks close; nothing is reclaimed)
  --> Drained (users.lock and state.lock exclusive) --reclaim()--> remove the generation's files, close both locks
```

`ResidentPart::serve(deadline, stop)` answers handshakes (one at a time) until a release of its generation is
requested, `stop` or the deadline; `drain(deadline, on_deadline, stop)` is the rest. `Drained` exists only with
`users.lock` held exclusively and is the only way to `reclaim`. A holder that gives up exits without reclaiming; the
next fill proves `users.lock` exclusively itself. A holder that dies at any step leaves a stale advertisement or
socket, reclaimed only under both locks. Nothing ever unlocks a descriptor: a lock ends when its descriptions close.
The pids `on_deadline` gets are unverified hints for an operator: a peer may have exited or its pid been reused, and a
holder of the users lock may never have handshaken (a descendant that inherited it, or a probe that did not attach);
they are never a list of processes to kill. Everywhere a part, claim or anchor ends, its segment locks close before
its lease lock (the epoch's or `lease.lock`), so an end waiting for the lease lock then finds the segment free rather
than busy for a moment.

### 12.5 Epoch end

`end_epoch` (section 11) also fences every local host's segment after the drain (no grant, fill or part holder of the
epoch is left, since each holds the journal lock shared): `state.lock` and `users.lock` are tried exclusively and held
until the end returns, and a stale advertisement and sockets are removed. A busy lock (a process that closed its copy
of the journal lock but kept a segment lock, such as a descendant of an attach that kept only the users lock) is
`EndError::SegmentBusy{host, what}` and the epoch stays committed. A remote fence takes the same two locks after
`lease.lock` and the GPU lock (busy: `FenceBusy`) and sweeps the advertisement and sockets with the records. A host
without a segment directory is free; nothing is created. The advertisement (version 2) carries the boot session of
the part holder that published it. Published in the boot measured now, it must name the lock files at the names
exactly (device and inode); published in another boot, its holder and users died with that boot and only the inode
numbers must match (a reboot may renumber the device). An advertisement that names other lock files (one was replaced
since) or does not read whole (an older format among them) fails both fences closed (`SegmentBusy`, `FenceBusy`),
sweeping nothing: a descendant may still hold the original users lock. Both fences read the advertisement with the
normal reader's checks (`Advert::decode`: its size, format, ids, key, host, hosts and a boot session as the kernel
gives it) before its boot counts as evidence: anything it refuses fails closed.

### 12.6 Failures

| Event | Outcome |
|---|---|
| stale advertisement (holder dead, reboot, older epoch) | an attach: `SegmentGone` or `NoSegment`, files untouched; a fill: reclaimed after both locks are held; an end: swept |
| a host without a segment directory, link or advertisement (paired attach) | `InvalidScope`, link errors or `NoSegment`; nothing held |
| admitting process killed at any step | its tries die with it; tickets and records are swept as before; anchors end with their links |
| partial acquisition | each attempt is all or nothing across local and remote segment locks |
| holder killed while serving or draining | `state.lock` frees; a replacement waits for `users.lock` exclusively, then reclaims |
| drain deadline | the hook only; the wait goes on; `stop` gives `Abandoned`, no reclaim |
| claim after a drain began | refused (`SegmentGone`), the offer stays until it expires; a `lease-exec` that connects later fails before it acknowledges |
| link lost or disconnected | never a release (as before); a remote try ends with its anchor |

### 12.7 Hold, attach, release and status

Holder process model. The library has no constructor of a `ResidentPart` from inherited descriptors, so the holder
runs in the process that obtained the part, and nothing else can make one:

- Lock host: `leoctl hold` itself. After the fill grant it calls `into_residents()` (every remote part claimed and
  acknowledged first) and runs `leo_shm::scoped::hold_part` on a thread of its own process.
- Host-a: `leo lease-hold --host H --manifest M --ttl S [--hf SNAP [--send-manifest M2 --listen IP:PORT]]`, an applet
  reached only as `leo <word>`. `leoctl hold` starts it over the pinned batch ssh (as `lease-exec`: batch mode, host
  key pinned, keep-alives, no pty) with the capability on its standard input, which stays open for the hold's life
  (EOF is the release). It claims, calls `Claimed::into_resident()` and runs `hold_part`, plus the HF sender in-process
  (`send_part`, a thread). Exit: the holder's code, 128+n after signal n,
  75 when the claim fails or is not a fill's.
- These are the only holders: no flag, capability or descriptor makes one anywhere else (section 15).
- `leo lease-segment --host H status | release --generation G`: a read of the advertisement and a same-user `Release`
  handshake; no authority is needed to ask. It serves `leoctl segment`, `request-release` and `status` for host-a.

`leoctl hold [--replace] [--model-dir D] [--ttl S] [--timeout S]` (lock host only, exactly two configured hosts; with no
epoch 75, naming `leoctl epoch begin`): a bad `--ttl` is exit 2.
The preflight (every host's sync record, the model dir and snapshot) runs, then the fill's key
(`leo_shm::scoped::segment_key`: for an HF fill a sha256 over the model dir's `provenance.json` (repo, revision,
conversion version, source files); for file mode the planned layout's sha256; a rank recomputes it from its own model
dir). It admits `Scope{every host, timed exclusive, shm fill}` through host-a's anchor within `--timeout` (default 0:
refuse at once, 75, naming the blocker and the live leases' owner files). A live generation is exit 1 naming
`--replace`, whether or not a lease is attached to it; `--replace` asks the advertised generation's holders to release
and waits at least 300 s. Under the grant it writes both manifests (`<data>/shm/manifest-<model dir name>.tsv`),
offers host-a's part, starts `lease-hold` there, waits for the acknowledged claim, becomes this host's part and
holds it. Once both hosts advertise the generation it prints `ready resident <bytes> <expires_unix> <sha> <pid>
generation <G>` and the `ready` event (plus `generation`). Each part (this host's in-process, host-a's in `leo
lease-hold`) drains at its own TTL, and a release request of the generation (`leoctl request-release`, reaching either
host) drains the part it reaches, after which `leoctl hold` asks the other part to release too; these drains send BYE
and wait for the part's users without bound (never kill, fail closed, section 16), and `hold` exits 0 once both
parts reclaimed. A **stop** happens only on SIGINT/TERM/HUP to `leoctl hold` (also while it waits for a drain), a part
that fails, or host-a's ssh session ending: the stopped part gives its users 30 s, then abandons (below). Exit 0 (TTL
or request), 128+n after signal n, 1 failed, 75 not admitted or a claim that did not complete. A holder dying at any
step leaves a stale advertisement: an attach finds it gone (`SegmentGone`), the next fill reclaims it, the epoch's end
fences it.

While a fill is admitted `leoctl hold` keeps an owner file (`purpose: leoctl hold: segment generation ...`) that
`status` shows; it is removed when the grant became the parts. The parts then hold the epoch (the journal lock shared,
host-a's `lease.lock`) but neither the timed lock nor a GPU lock: jobs without a segment run beside a resident
segment, and **the fill itself is not memory-reserving** (section 16).

Attach protocol. The generation's handshake socket never hands out the segment descriptor. Each generation has a
second socket `sock/<generation>.fd` (`SegmentRoots::fd_sock_path`). A client connects and sends the descriptor of the
users lock it holds (`SCM_RIGHTS`, the `142 + host` slot it inherited from its grant) with its hello; the holder
checks with `leo_lock::users_proof` that it is the file the advertisement records, held shared, and the advertisement
still live, and only then sends the segment descriptor. A client without proof gets nothing (fail closed, 2 s per
exchange, so a silent connection delays the others by at most that). The proof shows the lock is held, not whose: a
fresh descriptor that took a shared lock passes, and then genuinely holds it, so the drain waits for it too. The
client keeps a duplicate of the users descriptor for the mapping's life (`Client::attach_leased`,
`leo_weights::open_leased`, which also checks the advertised generation and key against what the model dir expects)
and exits (3) on BYE or when the holder is gone (`exit_on_bye`).

Drain. A release (request, TTL, stop) removes the advertisement and closes the
descriptor socket first, sends BYE to attached clients and waits for `users.lock` exclusively. It **never kills a
client**: `on_deadline` after 30 s only logs the hint pids and a `drain_waiting` event; a detached descendant that kept
the lock keeps the drain waiting, and so a replacement or `epoch end` waits (section 16). Once drained it unmaps,
waits for the pages to come back with both segment locks still held, then reclaims. A release or TTL drain waits
without bound; a stop signal gives the users 30 s, and then **abandons**: the part's locks close, nothing is
reclaimed, the holder exits 1 (`reason: abandoned`), and the next fill proves `users.lock` exclusive itself (so a
stale advertisement persists, and attaches find the holder gone).

`acquire --shm attach [--generation G]` admits an attach lease of the scope's hosts (default: the generation the lock
host advertises) through `admit_segment_remote`; nothing advertised is 75 before it enqueues. Its children get the
users locks at `142 + host`; an attach lease holds its hosts' GPUs (and timed lock) as any lease does. A launch
requires `--hosts all` with shm none or attach (section 13.3). `leoctl request-release [T]` asks every advertised
generation's holder on every host to release and waits up to T s for the advertisements to go (0 released or nothing
resident, 75 still advertised or a host that cannot be read). `leoctl segment [--model-dir D]` prints `resident
generation ...` when every host advertises the same live generation (and D's key, when given), `none`, `other` or
`unknown` (75), and emits the `segment` event with each host's report. Known gap: a hold still filling (no
advertisement yet) is not reached by `request-release`.

## 13. Command details

### 13.1 Acquire

```sh
leoctl acquire --timeout S --duration S [--purpose P] [--hosts all|NAME[,NAME...]] [--timed exclusive|shared|none] \
    [--shm none|attach [--generation G]] -- CMD...
```

For a single-host GPU command that can go on more than one host, use `--any-host NAME[,NAME...]` instead of
`--hosts`, with `--timed none` and no segment. The listed order is the preference when several hosts are free.
The command itself still starts on the lock host. For a remote grant it must use the offer channel and run on
that host through `lease-exec`; naming a host alone does not dispatch a command.

Without a lease, `acquire` (both host selectors), `hold` and `serve` refuse before starting an anchor or
queueing (exit 1) if they inherited a descriptor of `timed.lock` or have `LEO_TIMED_LOCK=held` and the
lock is held shared. A parent can pass just the marker and still block a timed-exclusive ticket ahead of
its child. Run the command outside the shared hold. The long check needs one exception: `acquire` with
`--timed none` and `--timeout` at most 60 s, which bounds the wait for each chunk.

Defaults: `--hosts all --timed exclusive --shm none`, so the command gets both markers
(`LEO_TIMED_LOCK=held`, `LEO_GPU_LOCK=held`) and existing session scripts and nested checks keep working. Host names are
leo.toml's `[[hosts]] name`s, `all` every host. On the lock host only. Steps:

1. Build the admission roots over the state layout and the configuration (`Layout::admission`).
2. For each remote host of the scope (after checking its anchor's install record, section 13.6), start an anchor over ssh:
   `ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -o ServerAliveInterval=15
   -o ServerAliveCountMax=3 -- <alias> exec <recorded leo> lease-anchor --host H`, linked through a `PipeStream`.
3. `admit_remote` until `--timeout` (signals stop the wait).
   When the head ticket waits on the timed lock itself, after a second and then every minute it looks up
   possible holders (section 13.5) without delaying admission. Waiters skip the scan during an exclusive run.
4. The owner file `<state>/leases/<grant>.json` (0600, temp file and rename): `grant`, `epoch`, `pid`, `purpose`,
   `hosts` (names), `timed`, `shm`, `since`, `duration_s`, `expires` (Unix seconds). Advisory: status reads it, nothing
   trusts it. It stays as long as the grant is not proven ended (its record gone or unheld; a held record that does not
   read is live): a descendant that keeps the lease past the command keeps it, and so does a listing or snapshot that
   cannot be read. The next scoped acquire sweeps the files of ended grants, race-free against concurrent acquires by
   order alone: it lists the owner files first and reads the grants after. An acquire publishes its record (held by
   its holders until the grant ends) before it writes its owner file, and grant ids are never reused, so every owner
   file in the listing belongs to a record published before the snapshot, which sees it held as long as it lives.
5. The command in its own process group, holding the grant (`Grant::inherit_into`) and, with remote hosts, the offer
   channel (section 13.2), for at most `--duration`, signals forwarded.
6. The end: every offer given out is cancelled; `Acked` is logged as claimed (its claimant holds its part until it
   exits), and `Unknown` as "a claimant may still hold the lease there, the epoch's end fences it". Nothing is
   concluded released. The grant is dropped (its anchors end), the anchors' ssh processes (its own children) get
   10 s to end and are then killed by pid, and the owner file is removed when the grant is proven ended (step 4).

### 13.2 Offer channel and applets

The grant and its anchor links live in the acquire process; its command needs one capability per remote rank. With
remote hosts in the scope the command gets one end of a Unix socket pair at descriptor 103 (`FD_OFFER`, free among the
children's numbers) and `LEO_LEASE_OFFER=103`; only descendants hold it, and holding it is the capability to ask.
Requests and replies are JSON lines, one request at a time: `{"host":H,"claim_ms":N}` is answered
`{"token_id":n,"capability":{lease,epoch,host,token}}` or `{"refused":"..."}`. A local host, a host outside the
grant and a malformed line are refused. The capability goes on `lease-exec`'s standard input, never in an argument.

The applets are reachable only as `leo <word>` (no alias, so installing and syncing are unchanged):

- `leo lease-anchor --host H`: an anchor, a fence or an identification (the first request decides) on its standard
  streams (stdio is pointed at `/dev/null` after the stream takes its own copies, so nothing else writes into the
  link). Lease directory and GPU lock from its own state dir; a missing lease directory refuses. Logs on standard
  error only. Exit 0 at the link's orderly end, 75 otherwise.
- `leo lease-exec --host H -- CMD...`: one capability line on standard input, then `claim`; CMD is spawned holding the
  claim (`Claimed::command`), in its own process group with standard input `/dev/null`, and `lease-exec` drops its
  own copies. It keeps reading its standard input: its end (the ssh client went away) or SIGTERM, SIGINT or SIGHUP
  sends SIGTERM to CMD's group, SIGKILL 10 s later. Exit: CMD's code (128+n), 75 when the claim fails (CMD never
  runs), 127 when CMD cannot start. There is no pty, which could echo the capability into the rank log. The supervisor turns a closed session
  into a stop.

### 13.3 Launcher

`leoctl run` verifies the lease on the lock host and requires every configured host with shm none or
attach (otherwise 4; an attach must be live). Its preflight checks the 24 GB floor, live launch
records, stray ranks and the sync records. The local rank inherits the lease; each remote rank asks for an
offer and runs through `lease-exec` over SSH without a pty. The capability goes on standard input, which
stays open for the launch. A remote refusal is a launch failure; it is never retried as a plain SSH launch.

`leoctl stop` under a committed epoch requires the same all-host scope, and does not signal the cooperative
supervisor. With no epoch it also stops a recorded leftover service. See
[Stop and failures](ops.md#7-stop-and-failures) for process matching.

### 13.4 Entry checks

- `leo-rank`, after its arguments parse (`--help` still works) and before any MLX or JACCL work: under a lease,
  `verify` on the lock host or `verify_remote` (this host's `lease/`) on another, for the host of `MLX_RANK`; the lease
  must hold it. Without a lease it refuses (75), including with no epoch. A lease
  without a segment runs it on the files (`leo_weights::open`: refused when they would leave
  less than 24 GB or the model dir has none); an attach lease maps the generation it is bound to, through the users
  lock at slot `142 + host` (on the lock host the grant's own descriptor must be among `Authority::shm_held`; on a
  remote host the claim's verification proves it), section 12.7; a fill lease is a holder's and is refused.
- `tools/timed-lock.pl`: with `LEO_LEASE` set it asks PATH's `leoctl lease verify --check PATH` (the tree that
  granted the lease): the lease verifies on the lock host, `nested(Check)` allows it (the lease holds the timed
  lock), and `PATH` is the lease's timed lock (same file). Any failure, or no leoctl, refuses (exit 1) before
  anything is taken. Without `LEO_LEASE`, the marker `LEO_TIMED_LOCK=held` is trusted only when `PATH`'s state dir
  proves no epoch: no `epoch/journal`, neither journal directory without the other, no guard link at `lock` or
  `dfly2-lock`, no `lease/` witness and no unreadable entry at those names. Otherwise it refuses (exit 1) before
  taking a lock, since a holder of the timed lock might be another lease.
  A waiting wrapper or focused preparation also names possible holders. Every child that inherits the
  descriptor keeps the lock. Start unrelated daemons outside it (see [ops.md, section 3](ops.md)).
- `tools/gpu-test.sh` under a committed epoch: shared timed lock for the wrapper's build, then a fresh shared
  hold for focused preparation. Release it before requesting the one-host `--timed none` grant: an earlier
  timed-exclusive ticket can block both candidates while waiting for that hold. An inherited timed hold without
  a lease is refused. The vision gate keeps `check.lock` but holds timed separately for its Cargo and listing
  commands, not around the focused runner. Under a verified lease that holds this host, the focused runner uses
  local Cargo without taking timed after GPU or requesting another grant.
- GPU tests (`leo_lock::test_gpu`): with `LEO_LEASE` set a test process nests (`<gpu.lock>.run`) only when its
  descriptors hold the GPU lock it takes (`leo_lock::lease_gpu`: the record at 100 is the file it names and held by
  it, it names that GPU lock, and the GPU slot's descriptor is that file and holds it); otherwise it fails at once,
  naming why, instead of waiting for its own lease's lock. This proves ownership, not the epoch binding.
  Without a lease, a GPU marker fails at once; without either, tests take the machine GPU lock.
- `leoctl lease verify [--host NAME] [--check PATH]`: the same proofs, read-only; exit 0 on success, 1 if not under
  a lease and the gate is not `NoEpoch`, 75 if no epoch or verification is refused. `--json` gives the `lease`
  event (`host`, `grant`, `epoch`, `hosts`, `timed`, `shm`, `generation`, `check`).

### 13.5 Status

`leoctl status [--json]` is read-only on the lock host (else 1). It always prints an epoch line in human
output, with begin instructions when the state is `none`. The JSON `epoch` object holds `state`,
`phase`, `id` and `detail`. States are `none`, `pending`, `committed`, `lost`, `orphan`, `corrupt`,
`boot_changed`, `roots_mismatch`, `unreadable` and `lease_host` (no journal but a witness stands or
cannot be inspected). See [schema 1](ops.md#schema-1) for the other fields.

Status lists advisory owner files before taking the snapshot of held grant records. A later snapshot may
show fresh live grants (with owner fields from a second listing) but cannot mistake them for ended grants.
The queue is a separate snapshot. Under a committed epoch it also checks each host's segments, including
the remote host through `leo lease-segment status` over SSH. An unreadable grant, queue or segment is
reported as unknown with its error, not empty or ended.

`timed_lock.may_hold` lists possible holders of the timed lock, shared or exclusive, one line per tree
(up to eight). It names the top process, its age and command, whether its parent is now pid 1 and a queue
ticket held in that tree. On macOS `lsof` shows `LCK` for a successful flock, not for a mere attempt at a
busy lock. The flag can outlive the lock. The report is advisory; `timed_lock.error` says if lookup failed.

### 13.6 Sync and install under an epoch

With no epoch and no claimed lease, `leoctl sync` bootstraps the installation (section 7).
`leoctl sync` under a lease that holds **every host with timed exclusive** (any shm mode) runs the usual sync;
without a lease under an epoch it is refused (75, naming `leoctl acquire --hosts all`), under a narrower lease 4.
Before any write it re-verifies the lease, reads each host's install record, re-measures each remote anchor and
compares it with the epoch's topology, proves each destination reaches the host and state dir the grant covers, and
uses pinned ssh (`StrictHostKeyChecking=yes`). The copy is rsync with checksums and rename (never `--inplace`), and
the record is written by atomic rename, so a running process keeps its old bytes. Before it writes and after it
recorded, it probes the original remote anchors (the offer channel's read-only `Cancel` of a reserved token): if one
died it exits 75 "sync outcome uncertain" and emits no `synced` event.

Recovering an interrupted sync. Before replacing the remote executable, scoped sync atomically records an intent in the
remote `<state>/install-pending` with the committed epoch ID, the old recorded build SHA-256 and the intended new build
SHA-256. If it is interrupted after the copy but before `install.txt` is updated, the next acquire can use that
executable only as an anchor: the record and aliases must still be valid, the intent must name this epoch and the
record's old SHA, and the installed remote executable and the lock host's current installed executable must both hash to
the intended new SHA. Normal launches keep the full sync-record check. Retry `leoctl acquire --hosts all --timed
exclusive ... -- leoctl sync` with the same local candidate, and do not install another build before retrying. If the
candidate can no longer be proved, admissions refuse, but while the compatible anchor applet is reachable `epoch end`
can still fence against the original measured identity and `epoch clear-witness` can still identify and fence a leftover
witness; neither depends on unchanged binary stats, and a missing or incompatible executable, an unreachable host or a
wrong measured identity still refuses. The intent is discarded once a remote install record is written, and ignored
when the named epoch or old record no longer matches. This repairs retryability, not the atomicity of the file set.

A scoped `acquire` does not run the cluster-wide `install::check`: it needs only what its anchors need
(`install::check_anchors`: the host's record parses as `format: 3` and its recorded `leo` and aliases are unchanged),
so an install or a config edit does not deadlock the sync that is run inside an acquire. The launchers (`run`, `serve`,
`hold`) keep the full check, so launch safety is unchanged. The record is `format: 3`; old trees refuse it and
name `leoctl sync`.

What this does not give: (1) the wire and handshake formats must stay compatible between the installed lock-host
build and the build recorded on the remote host for the whole epoch (anchors speak `v:2` frames): a sync inside an
epoch must not ship a protocol change, and a wire change requires ending the epoch first; (2) if an original anchor
was lost mid-copy, a remote-only `--timed none` lease could take that host's GPU in the window and run against a mixed
old/new binary and config set (the file set update is not atomic, though each file is); (3) a crash after the local
retirement of an epoch may leave advisory `<state>/leases` and `<state>/admission` on the lock host, which a later
`begin` refuses until `epoch recover` removes them with no epoch standing (section 14).

### 13.7 Serve

Two forms over leases (`leoctl/src/service.rs`); with no epoch `serve` refuses (75):

- **Exclusive**: `leoctl acquire --hosts all --shm attach --timeout S --duration S -- leoctl serve [...]`. The command
  verifies its lease (section 13.3) and requires it to attach (else 4, naming `leoctl hold`: the attach lease is the
  proof that a segment is resident, so no hold is started), then launches the ranks and the forward to rank 0.
  `--no-preempt` and `--grace` are rejected (exit 1).
- **Cooperative** (plain `leoctl serve`, no lease): a foreground supervisor on the lock host. It admits
  `Scope{every host, timed none, shm attach}` through the same queue as every other lease, holds the grant, runs the
  launcher as its child under it (`leoctl --json serve --label L-n --forward-port P ...`, the offer channel
  served on every tick) and keeps the 503 front on `ports.http` for its whole life, spliced to the launch while it
  serves. It does not take the timed lock while serving. It refuses a second service, a live launch and a local rank 0.
  Its states are `starting`, `serving`, `draining`, `preempted`, `restarting`, `stopping`, `stop_unverified`,
  `stopped` and `failed`, in `<state>/service.json` and the service directory's `events.jsonl`. Its owner file
  (`<state>/leases/<grant>.json`, `service` the preemptible flag) is how a waiting `acquire` names it.
- **No segment.** The attach needs the generation the lock host advertises. With none, it waits while a fill (a live
  fill grant or a queued fill, such as someone's `leoctl hold`) or its own hold is under way, and otherwise starts a
  detached `leoctl hold` (the TTL is leo.toml's `[hold] serve_ttl_s`, the fill's admission bounded at 600 s), backing
  off after one that fails; that hold outlives the service (release it with `leoctl request-release`). A segment
  released or replaced under the service ends its ranks (they exit on BYE); the supervisor then waits for the next
  generation or starts a hold, whoever started the old one. It holds no grant while it has no generation.
- **Yield** (preemptible, the default). Every 200 ms, while serving, it reads the admission queue. A live ticket whose
  scope is not `Scope::compatible` with its own (every scope that wants any host, as the service holds every host's
  GPU), or that cannot be parsed, means a lease is waiting: the front goes 503 (`draining`), SIGUSR1 drains the launch
  (`--grace` seconds, default 30, for accepted requests), no rank may be left on any host, and the grant is dropped
  (`preempted`). It then waits until no live conflicting ticket or grant remains and queues again behind whoever asked
  (`restarting`, the endpoint stable). A queue that cannot be read is said once and serving goes on (it hides a
  waiter; it never reads as an empty queue silently). It yields to tickets only: a routine check or unleased GPU
  test takes no ticket and cannot be yielded to.
- **`--no-preempt`.** It never reads the queue and never yields. A waiting `acquire` says `waiting for non-preemptible
  service (pid N, since T)` (once when it starts waiting, every 30 s, and at its timeout, exit 75); stop it with `leoctl stop --service`.
- **Failure and stop.** A first launch that ends before ready ends the service with the child's code; later ones are
  retried for ever: 10 s after one that was ready, else after 10 s doubling per failure in a row, at most 300 s. The
  grant is dropped only once no rank is left on any host (`stop_unverified` otherwise, retried every 10 s); a
  supervisor killed with SIGKILL closes the child's stdin, which stops the child, and the grant ends with the last
  descendant holding it. `leoctl stop --service` (`service.json` and signals, no lock involved) is allowed under a
  committed epoch without a lease, and SIGINT/SIGTERM/SIGHUP stop the supervisor in any state (waiting for a segment,
  for admission, serving, draining). Plain `leoctl stop` under an epoch needs a lease (section 13.3). Under a lease
  `stop --service` is refused (75).

Reporting and details. `service.json` has a `scoped` object (`grant`, `generation`; `grant` null while it waits or has
yielded); `status --json`'s service object has `lease` (`grant`, `generation`) and each `leases[]` entry has `service`
(`{preemptible}` or null); `events.jsonl` has `lease`. A waiting scoped `acquire` prints `[lease] waiting for
non-preemptible service (pid N, since T)` (or `waiting for the preemptible service (pid N, since T) to yield`) at its
first wait and every 30 s, and appends it to its timeout failure (75). A `leoctl hold --replace` releases the old
generation before it queues, which ends the service's ranks without a drain; its ticket (a fill scope) is then a yield
trigger like any other. The cooperative serve needs a remote rank 0, a free `ports.http` and `[hold] serve_ttl_s`;
exit codes: 4 port in use, another service live, a launch active or the install check; 1 no remote rank 0, no
`serve_ttl_s` or usage (`--throttle` or `--drain-grace` among the rank arguments, a bad label); 75 if the epoch
cannot admit; a first launch that ends before ready returns the child's code; a stop signal returns 128+n;
`stop_unverified` 1. A segment released, replaced or expired under the service stops its ranks and it relaunches after
its backoff (a new hold when nothing is advertised). A stop signal while `stop_unverified` exits 1 and the grant lives
on with the stray ranks' descriptors. A live service holds a grant, so stop it (`leoctl stop --service`) before
`leoctl epoch end` or `recover`, or the end's fence waits and times out (75).

Races: between a fill's grant closing and its advertisement appearing, a supervisor that sees neither a segment nor a
fill may start a second `leoctl hold`; it is refused at admission and backs off. A queue that cannot be read is logged
once and serving goes on, so the service cannot yield while it is unreadable. `service.json` is updated before the grant
is dropped, so a requester never finds the file naming a grant that is gone.

GPU tests. The grant holds every host's GPU lock, and on the lock host that is `<state>/gpu.lock`, the GPU *test* lock:
a serving (or attaching) lease excludes checks' GPU tests for as long as it holds. An unleased GPU test takes no
ticket, so the service cannot yield to it: the test waits up to `LEO_GPU_LOCK_TIMEOUT` (default 3600 s). A focused
run requesting its own grant does take a ticket. See section 17 for a measured wait probe.

## 14. Epoch commands

`leoctl epoch status|plan|begin|end|recover|clear-witness` (`leoctl/src/epoch.rs`), on the lock host only (they say so
elsewhere and refuse), never under a lease (exit 1: an epoch is not begun or ended from inside one). `begin`, `end`,
`recover` and `clear-witness` serialize through an exclusive no-create `flock` on the state directory plus the
library's journal lock, so two lifecycle commands never interleave across the gap between a fenced end and the
removal of a witness. All remote probes and commands use one pinned batch ssh (`BatchMode=yes`,
`StrictHostKeyChecking=yes`, `ConnectTimeout=2`) with an absolute deadline and a bounded read; an empty or
unparsable reply is never evidence of absence.

The dev-only `test-epoch-pause` feature lets
integration tests stop `begin` and `end` at durable journal steps. `tools/check-run.sh` refuses if that feature is in
`cargo tree -p leo -e normal,build`, and runs leoctl unit tests and clippy without the test feature.

- `epoch status`: the journal's state, phase and id; for a managed epoch its topology (lock host, anchors); and for
  every remote host its witness (`present`, `absent` or `unreadable` with the error; a failed probe is reported, never
  "absent"), against the recorded witness path when the journal is readable. `--json`: the `epoch` event: `state`,
  `phase`, `id`, `detail`, `topology` (`lock_host`, `anchors`, each with its `machine` and `volume` fingerprints),
  `topology_error`, `witnesses` (`host`, `state`, `error`), `witness_error`. Exit 0 whenever it could report.
- `epoch plan`: begin's preflight, read only; exit 0 ready, 4 blocked, one `blocked: ...` line per blocker; `--json`
  `epoch_plan` (`ready`, `blockers`). The blockers: not on the lock host; more than 32 hosts; `LEO_LEASE` or `LOCK`
  set; a local epoch state other than none, or a witness; a `lock` or `dfly2-lock` entry; non-empty `leases/` or
  `admission/`; the journal, private or admission dir present but not a private (0700) directory; `service.json` or
  `launch.json` live; an unreadable install record, or `install::check` failing (record formats and builds differ, the
  config changed, a binary changed since the sync), or a local record naming another state dir; on every remote host a
  witness already standing; and per host a stray rank or an older build's `leo-shmd hold` found by `pgrep`
  (diagnostics only, see section 6). It does not prove the freeze.
- `epoch begin --frozen [--timeout S]` (default 30, at most 86400): without `--frozen` it exits 4 naming section 6.
  Otherwise: the lifecycle lock; the preflight again (any blocker: 4, nothing changed); the journal, private and
  admission dirs (0700); for each remote host its lease directory (its witness) made 0700 under the witness lock (an
  exclusive `flock` on the remote state directory, at most 8 s) and its device and inode printed, then a fresh anchor
  over the pinned ssh whose `identify` must measure exactly that witness; the topology; `Epoch::lock` and
  `begin_managed`. It emits `epoch_began` (`id`). On a failure it removes only what this run staged (the directories
  it made, and a remote witness only with positive evidence that no epoch was published, by exact device and inode
  and holding at most its `lease.lock`), and says `use epoch clear-witness` when a witness may be left. An
  interruption (SIGKILL) at `Intent` or `Planned` leaves a pending journal: `epoch recover` rolls it back.
- `epoch end --frozen --timeout S [--rebooted HOST]...` (`--frozen` and `--timeout` required): only from `Committed`
  or `Pending(Ending)` (so it also resumes an interrupted end; `boot_changed`: 75, naming `recover --rebooted`); the
  configured hosts must equal the recorded topology; install records are read (to locate each host's recorded
  executable; no `check_anchors` here, the fences' identity check binds the hosts); for each
  `--rebooted` remote host (an unknown name or one given twice: 2; the lock host: 4) a fresh anchor's `Measure` must be
  its recorded identity in a new boot (else 75, nothing changed); one fresh anchor per recorded remote host; then
  `end_epoch_rebooted` (drain, the lock host's timed, GPU and grant-record fence, every local segment fence, every
  remote fence, `Ending`, removal of the guards) within `--timeout`, SIGINT/TERM/HUP stopping it. A detached
  descendant, a live lease, a holder that does not drain, or a check or GPU test on the lock host makes it time out
  (75) with the epoch still committed; a plain end refused `WrongAnchor` points at `docs/lease-recovery.md`. Only
  after it returned does it remove each remote witness, by the identity fenced (the measured one for a rebooted host):
  under the witness lock it checks the device and inode, renames the witness to a retirement name and deletes only
  that, a retry finishing what an interrupted one left; then `<state>/leases` and `<state>/admission`. A failure
  there is exit 1 "the epoch ended, but cleanup is incomplete" naming `epoch clear-witness`.
- `epoch recover [--rebooted LOCK_HOST]`: no epoch: removes leftover `<state>/leases` and `<state>/admission` under the
  journal lock (a held lock: 75, nothing removed), then check remote witnesses with `status`;
  `Intent`/`Planned`: the library's rollback, the remote witnesses stay (`clear-witness` fences and removes them); a
  managed `Ending`: refused, use `epoch end` (fresh fences are needed); `boot_changed`: refused (75), naming
  `--rebooted`; other states: refused. Committed: reports it. With `--rebooted` and the lock host's name (an unknown
  name: 2; a remote host's: 4): only on `boot_changed`, `Locked::rebind` (section 5), then as without it; a managed
  epoch that is then ending exits 0 and prints the next `epoch end` command. On a journal of this boot in any phase,
  or with no epoch, `--rebooted` refuses (75: "this host did not reboot since the journal was written", nothing
  changed or removed) and names the unflagged command for that state (`epoch recover` or `epoch end --frozen
  --timeout S`), which is also the retry after a rebind interrupted after its journal write.
- `epoch clear-witness --host NAME`: only with no local journal or guard; the witness must be a private directory with
  at most a regular `lease.lock`; a fresh anchor identifies it, a second fences that host (proving no lease holder, GPU
  holder or segment holder there), then the witness is removed by identity (as `end` removes it). With no witness it
  finishes a removal interrupted between its rename and its deletion. This closes the crash gap between a fenced end
  and its removal, and the rolled-back begin. It measures the host now, so it works after a reboot of that host.

## 15. Lock-path audit

Command routing precedes any work. Grants recheck the journal under lock and use the same configured
roots for admission, verification and fence measurements. See sections 3 and 13.4 for entry checks.
The command/rank process tests in `crates/leo/tests/lease_audit.rs` check refusals and no writes.

| Path | Locks or state involved |
|---|---|
| `acquire`, cooperative `serve` | shared journal lock, queue ticket, requested timed lock, granted hosts' GPUs and remote anchors |
| `hold`, attach | admission, segment state and users locks; fill parts release timed and GPU locks after claim |
| `run`, leased `stop`, exclusive `serve` | verify all-host grant; launch record and installed ranks; serve needs attach |
| `sync` | under an epoch verify all hosts and timed exclusive, otherwise bootstrap with no lease |
| `epoch begin`, `end`, `recover`, `clear-witness` | lifecycle and journal locks, guards and witnesses; end fences timed, GPU, grants and segments |
| Routine check | `check.lock`, shared `timed.lock`, then machine GPU test lock; a verified nested check uses inherited timed and GPU authority |
| Focused GPU run | shared `timed.lock` for preparation, released before queueing for a GPU; no new locks for preparation under a verified enclosing lease |
| GPU test process | machine `gpu.lock`, or `gpu.lock.run` with verified inherited GPU ownership |
| Older builds | not subject to this gate; the two guards protect only the canonical coarse lock names (sections 4 and 6) |

## 16. Limits and open risks

- The pre-flag and unflag-to-unlink windows (section 4); the moved, unflagged link a stalled reaper leaves behind
  (`lock.stale.*`) is debris for the operator, not removed by the guard.
- Identity is device plus inode, bound also to the unique private path; across a reboot only the evidence-checked
  rebind (section 5) and a remote fence bound to a verified new measurement (section 11) relax the device number, and
  rely on the machine and volume fingerprints. A clone or restore that keeps the volume UUID and inode numbers is not
  told apart from the original.
- `freadlink` needs macOS 13 or later.
- Guard tests passed in scratch APFS directories on the lock host's state volume (2026-12-14, section 17).
  Journal durability is checked by step order, not by power loss.
- Process-death tests SIGKILL a child at each of the 31 `begin` steps (the three journal writes' five inner steps
  included) and the 22 `end` steps, then recover in the parent; they also show that a surviving grandchild does not
  keep the journal lock and that two processes racing `begin` get one epoch. A managed epoch is stopped in-process
  (as a crash would, no cleanup) at every `begin` and `end` step, and the fenced end is killed after `Ending` in a
  real process with a simulated remote host. One Mac only; no real remote host or network failure is tested.

- A half-open SSH connection can keep the anchor's hold until TCP keep-alives end it; fences also wait
  until their deadline or until their connection closes. Unreachable or rebuilt hosts cannot be fenced.
  See section 8 and [lease-recovery.md](lease-recovery.md) for what reboot evidence permits. Recovery from
  a real reboot has not been exercised on hardware.
- Memory checks are check-then-act, not reservations. Admission gives up the timed and GPU locks once
  both fill parts are claimed. Unlocking users does not prove that pages have been returned. Monitor both
  hosts through fill and drain; see [Resident weights](ops.md#4-resident-weights).

### Segment limits

- A detached attached descendant blocks replacement. The drain is proved only by `users.lock` exclusive, and a
  deadline is not proof. A descendant that inherited the lock and detached (`setsid`, or a command that outlives its
  parent) keeps it; the holder knows only the pids of peers that attached through a handshake (hints, section 12.4) and
  cannot signal the rest.
  The holder therefore waits and a replacer refuses or times out until that descendant exits, and only an operator
  stopping that process ends it. This is fail closed: nothing is killed at a deadline.
- Mappings outside the lock are invisible. Exclusive `users.lock` shows that no holder of the lock remains, not that
  no mapping does: a process that maps the segment without holding the lock (a descendant that closed its
  descriptors after mapping) escapes the drain, and a fill after it can double the wired memory. The holder
  (section 12.7) hands the segment descriptor only to a peer that proves the users lock shared; what a client does
  with the descriptor afterwards is trusted.
- Lock ownership is not attachment (section 12.2): attach authority needs the live handshake, and a fresh description can hold
  a shared lock genuinely. Flock has no writer preference, so a peer that skips validation can only delay a drain.
- A broker's record never proves a remote host's attachment (section 12.2); a remote host's coverage exists only where it was
  claimed.
- A fill grant runs no command, and a fill claim's children cannot verify: the state lock stays with the part (section 12.3).
- The remote anchor keeps its copy of a fill's state lock until the broker's grant ends (section 12.3).
- A fill hands each host's part exactly once; a second token is refused, and a lost acknowledgement stays consumed.
- Handshake waits are bounded at 2 s per read and write, at the handshake in admission, at the anchor's `Try` and
  claim, in `lease-exec` and `verify`, in a release request and in the part holder's serve loop. Measured on scratch
  directories of one Mac (2026-12-13): closing a listener does not always reset a connection queued on it at that
  moment, so an attach or a release request racing a close waits up to 2 s before it fails.
- Directories and sockets are trusted to be private to the user (0700, no symbolic links followed, the handshake peer
  must be the same user); a peer of another user is refused.
- Trust boundary: the segment directory is private and its lock files are never removed or replaced. A same-user
  process that does so is outside the model (it could as well delete the advertisement). The identity checks are
  defence in depth: the advertisement records both lock files; a part that finds one replaced when it stops or ends
  leaves the advertisement in place (`UsersReplaced`), and a fill and both fences fail closed on it. A replacement made
  after the advertisement was legitimately removed is detected by no one.
- The 2026-12-15 trial exercised real ssh, real-size fill and drain, and mapping on both ranks. See section 17
  for measured headroom and the cases not covered.

## 17. Dated measurements

### Trial record, 2026-12-15

One controlled two-Mac trial on `4c6e392`, using the existing Flash-1017 configuration. The live steps (02:21–02:47
UTC) were unthrottled. The one-Mac preflight and checks ran on 2026-12-14; both checks ran during the 80 W quiet
window. Memory figures below are sampled available memory in decimal GB. No permanent cutover was made.

These rows record the procedure and build configuration of that trial, not the current runbook.

| Row | Result | Evidence |
|---|---|---|
| 1 | Pass | APFS, scratch on the lock host's state volume: 290 passed, 0 failed, 40 s. |
| 2 | Pass | Strict ssh and the recorded `lease-segment` applet both exited 0; one JSON line naming the missing lease directory. |
| 3 | Pass | The default dependency tree lacked the begin feature. The installed plain build refused `begin` with exit 4; the state listing stayed unchanged. |
| 4 | Pass | Gate build synced with matching format-3 records; `epoch plan` exited 0 with no blockers. |
| 4b | Pass | Longest socket paths: host-a 84 bytes, host-b 90 bytes (limit 103). |
| 5 | Pass | Dry-cycle end removed the witness; no epoch remained and coarse acquire worked. See D1 and D5 below. |
| 6 | Pass | Both ranks reached `hello`, exchanged identical data, and exited 0; no stray processes. |
| 7 | Pass | Matching 159,996,968,960-byte resident generation. S1 minima: host-a 97.66 GB, host-b 86.23 GB. S5 verified real maps. |
| 8 | Pass | Exclusive and cooperative serve, one yield/relaunch, non-preemptible timeout, and clean stop. |
| 9 | Pass for this trial only | The unplanned-rollback gap was accepted on 2026-12-14. No outage or reboot was attempted. |
| 10 | Pass for this trial only | Other GPU tests paused. One test waited on the GPU lock for at least 12.00 s; then its own PID was stopped. |
| 11 | Pass | `check.sh`: 1,633 passed, 64 ignored, 999 s. `check-long.sh`: 39 passed, 4,184 s. No failures. |

| Step | Result | Evidence |
|---|---|---|
| D1 | Pass after correction | First begin ended early after the original acquire command exited 2 for missing flags. Re-begin succeeded; the corrected command and other five probes all refused with 75. |
| D2 | Pass | All three scoped acquires exited 0; grant logs showed the scopes. The short grants were not sampled live by `status`; none remained. |
| D3 | Pass | Both ranks reached `hello` and exited 0, which requires passing the entry check. Successful verification emits no separate log line. |
| D4 | Pass | Unleased sync refused with 75. Both in-lease syncs (gate, then plain) emitted `synced`; installed plain begin refused with 4. |
| D5 | Pass | End at 02:26:58 UTC: exit 0, witness absent, guards/journal/leases/admission gone, coarse acquire exit 0. |
| D6 | Pass | The resident/serve epoch committed at 02:27:34 UTC after reinstall, sync, and plan. |
| S1 | Pass | Full-size fill: 39.7 s (holder timer); matching advertisements, one remote holder, both above the floor. |
| S2 | Pass | Two attached `hello` launches exited 0 and left the generation resident. Model mapping was exercised at S5, not here. |
| S3 | Failed expectation | Safe refusal, but exit 1 naming the resident generation, not 75 naming the attach blocker. Replacement admitted after the attach ended and published a new generation (39.4 s fill, 74.4 s command to ready). The expectation was wrong: exit 1 is the intended refusal (section 12.7). |
| S4 | Pass | Release exited 0 and advertisements cleared; holders exited and returned the pages about 22 s later. |
| S5 | Pass | Exclusive ready, both ranks mapped the resident generation, short chat HTTP 200 in 1.24 s; both exclusive flags refused with 1. Lease expired after 300 s (124), leaving the segment resident. |
| S6 | Pass | Cooperative front gave 503 with `Retry-After` before serving (~6.4 s from start to ready); short chat HTTP 200. Reused the segment. |
| S7 | Pass | Waiting acquire granted in 1.79 s; same endpoint resumed after a sampled 9.27 s 503 window. Non-preemptible acquire timed out at 180 s (75), all 951 serving samples HTTP 200. Both supervisors stopped cleanly. |
| S8 | Pass | End with resident weights refused at 30 s (75), still committed. After release and drain, fenced end exited 0 at 02:47:40 UTC. |

Final state: plain build installed and synced, matching format-3 records, `begin` refused with 4, coarse acquire
exited 0, no epoch or witness and no lease, service, resident segment, or stray process. The model configuration
was unchanged.

- Host-a's non-interactive `PATH` did not include its install directory; the recorded absolute path worked.
- First serve of a new build invalidated 3,567 old build-keyed prefix-cache files per rank. Repeated trial serves
  used the new build; do not assume that a restore or upgrade preserves old warm-cache entries.
- The S3 replacement timing is confounded: the memory monitor missed the first ready line and stopped its own
  old holder after replacement had requested release. The attached ranks still exited normally and replacement
  was not admitted early.
- Reboot and ssh-outage recovery, interrupted sync, forced BYE to a mapped serving rank, long-running service,
  and the cooperative service's own fill branch were not exercised in this trial (see the 2026-12-22 record below
  for a later fill). The GPU-test probe bounds the wait from below; it did not measure how long a test would wait
  before admission or timeout.

### Cooperative service, 2026-12-22

On 2026-12-22 a cooperative service with no segment resident started its
own hold (46.3 s to ready, holder timer) and served 58 s after its start. It yielded once to a lease of
host-b, granted 2.1 s after it began to wait and held for about 4 s, and served again by itself on the same
endpoint: 31 samples of 503 at about 0.5 s intervals, about 16 s. The segment stayed resident throughout, a short
chat answered before and after, and the stop, the release and both holders' page return were clean.
