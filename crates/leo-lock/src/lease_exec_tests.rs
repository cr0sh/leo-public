//! `lease-exec` against an anchor in a thread: no claim under a lease, a claim stopped at each step runs nothing and
//! is never reported acknowledged, and the command's descriptors and environment.

use std::ops::ControlFlow;
use std::process::Command;
use std::time::Instant;

use crate::admission_tests::{LIMIT, is_free};
use crate::anchor_tests::{Remote, id};
use crate::broker::Handoff;
use crate::lease_exec::{ClaimError, claim, claim_hooked, exec_step_names};
use crate::testutil::eventually;

/// A process under a lease cannot claim, and its attempt consumes nothing.
#[test]
fn a_nested_claim_is_refused() {
    let r = Remote::new(0);
    let (mut link, t) = r.granted(&id(1));
    let cap = link.offer(&id(1), &id(2), 1, LIMIT).unwrap().capability;
    let e = claim_hooked(&r.roots, &cap, Instant::now() + LIMIT, true, |_| {
        ControlFlow::Continue(())
    });
    assert!(matches!(e, Err(ClaimError::Nested)));
    let held = claim(&r.roots, &cap, Instant::now() + LIMIT).unwrap();
    assert_eq!(link.outcome(1, Instant::now() + LIMIT), Handoff::Acked);
    drop((held, link));
    t.join().unwrap().unwrap();
}

/// A claimant that stops at any step gets nothing, and the broker never hears `Acked` unless the acknowledgement
/// arrived. A cancel tells it, since the anchor reports a claim it took before it reads the next request: before the
/// descriptors went out the offer may still be pending (a claim from a peer already gone is refused unconsumed),
/// after they went out it is unknown.
#[test]
fn a_claim_stopped_at_any_step_holds_nothing() {
    let steps = exec_step_names();
    assert_eq!(steps.len(), 4);
    let r = Remote::new(0);
    let (mut link, t) = r.granted(&id(1));
    for (n, at) in steps.iter().enumerate() {
        let token_id = n as u64 + 1;
        let cap = link
            .offer(&id(1), &id(2), token_id, LIMIT)
            .unwrap()
            .capability;
        let got = claim_hooked(&r.roots, &cap, Instant::now() + LIMIT, false, |s| {
            if s == at {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        });
        assert!(matches!(got, Err(ClaimError::Interrupted)), "{at}");
        let h = link.cancel(token_id);
        let fine = match at.as_str() {
            "Connected" | "ClaimSent" => matches!(h, Handoff::Cancelled | Handoff::Unknown(_)),
            "FdsReceived" => matches!(h, Handoff::Unknown(_)),
            // acknowledged; the go may or may not have reached it
            _ => matches!(h, Handoff::Acked | Handoff::Unknown(_)),
        };
        assert!(fine, "{at}: {h:?}");
        assert!(matches!(
            claim(&r.roots, &cap, Instant::now() + LIMIT),
            Err(ClaimError::NoOffer)
        ));
    }
    drop(link);
    t.join().unwrap().unwrap();
    // only the anchor held the GPU, and it is gone
    eventually(LIMIT, || is_free(r.gpu()) && is_free(&r.lease_lock()));
}

/// The command holds the record at 100, the lease lock at 101 and the GPU lock at `110 + host`, with `LEO_LEASE`
/// and without the legacy markers.
#[test]
fn the_command_inherits_the_claim() {
    let r = Remote::new(0);
    let (mut link, t) = r.granted(&id(1));
    let cap = link.offer(&id(1), &id(2), 1, LIMIT).unwrap().capability;
    let mut held = claim(&r.roots, &cap, Instant::now() + LIMIT).unwrap();
    let mut cmd = Command::new("/bin/sh");
    cmd.args([
        "-c",
        "test -e /dev/fd/100 && test -e /dev/fd/101 && test -e /dev/fd/110 && ! test -e /dev/fd/111 \
         && test \"$LEO_LEASE\" = \"$1\" && test -z \"${LEO_GPU_LOCK+x}${LEO_TIMED_LOCK+x}\"",
        "sh",
        &id(1),
    ])
    .env("LEO_GPU_LOCK", "held")
    .env("LEO_TIMED_LOCK", "held");
    held.command(&mut cmd);
    assert!(cmd.status().unwrap().success());
    drop((held, link));
    t.join().unwrap().unwrap();
}
