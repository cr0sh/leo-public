//! Tickets: format, liveness, sweeping and sequence numbers.

use std::fs;

use crate::admission_tests::{LIMIT, hosts, scope};
use crate::lease_fd::{LeaseFd, Mode};
use crate::queue::{self, Listed};
use crate::scope::{HostSet, Scope, Shm, Timed};
use crate::testutil::{Scratch, eventually};

fn dir(s: &Scratch) -> std::path::PathBuf {
    let d = s.path().join("queue");
    fs::create_dir(&d).unwrap();
    d
}

/// The format.
#[test]
fn tickets_round_trip() {
    for h in [hosts(&[0]), hosts(&[1]), hosts(&[0, 1])] {
        for t in [Timed::None, Timed::Shared, Timed::Exclusive] {
            for shm in [Shm::None, Shm::Attach, Shm::Fill] {
                let sc = Scope { shm, ..scope(h, t) };
                assert_eq!(queue::decode(&queue::encode(&sc)), Some(sc));
            }
        }
    }
    for bad in [
        "",
        "leo-lease-ticket 2\n",
        "leo-lease-ticket 2\nhosts 0\ntimed none\nshm none\n",
        "leo-lease-ticket 2\nhosts 1\ntimed sometimes\nshm none\n",
        "leo-lease-ticket 2\nhosts 1\ntimed none\nshm none\nextra\n",
        "leo-lease-ticket 2\nhosts 1\ntimed none\nshm none",
        "leo-lease-ticket 2\nhosts 1\ntimed none\nshm both\n",
        // the old format and a ticket without the segment line
        "leo-lease-ticket 1\nhosts 1\ntimed none\n",
        "leo-lease-ticket 2\nhosts 1\ntimed none\n",
    ] {
        assert_eq!(queue::decode(bad), None, "{bad:?}");
    }
}

/// Liveness, order, unparseable and dead tickets, temporaries, sequence numbers.
#[test]
fn live_dead_and_unparseable_tickets() {
    let s = Scratch::new();
    let d = dir(&s);
    let a = queue::create(&d, &scope(hosts(&[0]), Timed::None)).unwrap();
    let b = queue::create(&d, &scope(hosts(&[1]), Timed::Shared)).unwrap();
    assert_eq!((a.seq, b.seq), (1, 2));
    let listed = queue::list(&d).unwrap();
    assert_eq!(
        listed,
        vec![
            Listed {
                seq: 1,
                scope: Some(scope(hosts(&[0]), Timed::None)),
                live: true
            },
            Listed {
                seq: 2,
                scope: Some(scope(hosts(&[1]), Timed::Shared)),
                live: true
            },
        ]
    );
    // conflicts: host overlap, timed exclusive against shared; disjoint hosts do not
    assert!(listed[0].conflicts(&scope(hosts(&[0, 1]), Timed::None)));
    assert!(!listed[0].conflicts(&scope(hosts(&[1]), Timed::None)));
    assert!(listed[1].conflicts(&scope(hosts(&[0]), Timed::Exclusive)));
    assert!(!listed[1].conflicts(&scope(hosts(&[0]), Timed::Shared)));

    // a temporary is ignored by list and removed by sweep
    fs::write(d.join("tmp.1.1"), "x").unwrap();
    assert_eq!(queue::list(&d).unwrap().len(), 2);

    // an unparseable live ticket conflicts with everything
    let junk_path = d.join(queue::ticket_name(5));
    fs::write(&junk_path, "garbage").unwrap();
    let junk = LeaseFd::try_lock(&junk_path, Mode::Exclusive)
        .unwrap()
        .unwrap();
    let l = queue::list(&d).unwrap();
    let j = l.iter().find(|l| l.seq == 5).unwrap();
    assert!(j.live && j.scope.is_none());
    assert!(j.conflicts(&scope(hosts(&[1]), Timed::None)));

    // b dies; its ticket is dead, ignored, and the next sequence number still follows the highest present
    b.leave(false);
    eventually(LIMIT, || {
        queue::list(&d)
            .unwrap()
            .iter()
            .any(|l| l.seq == 2 && !l.live)
    });
    let dead = queue::list(&d).unwrap();
    assert!(
        !dead
            .iter()
            .find(|l| l.seq == 2)
            .unwrap()
            .conflicts(&scope(hosts(&[1]), Timed::Shared))
    );
    drop(junk);
    let c = queue::create(&d, &scope(hosts(&[0]), Timed::None)).unwrap();
    assert_eq!(c.seq, 6, "max + 1, dead ones included");

    // sweep removes dead tickets and temporaries, never a live ticket
    queue::sweep(&d).unwrap();
    let left: Vec<u64> = queue::list(&d).unwrap().iter().map(|l| l.seq).collect();
    assert_eq!(left, [1, 6]);
    assert!(!d.join("tmp.1.1").exists());
    c.leave(true);
    assert!(!d.join(queue::ticket_name(6)).exists());
    a.leave(true);
    assert!(queue::list(&d).unwrap().is_empty());
}

/// `blockers` finds what a walk of the whole list finds, for every scope and position, over tickets that are live and
/// dead, compatible and conflicting, readable and not.
#[test]
fn blockers_agree_with_the_list() {
    let s = Scratch::new();
    let d = dir(&s);
    let make = |h: &[u32], t| queue::create(&d, &scope(hosts(h), t)).unwrap();
    let dead = make(&[0, 1], Timed::Exclusive);
    let _live = [
        make(&[1], Timed::None),
        make(&[2], Timed::Shared),
        make(&[0], Timed::None),
        make(&[0, 1], Timed::Exclusive),
    ];
    dead.leave(false);
    // a gap, then a live ticket that does not read and a dead one
    let junk = |seq| {
        let path = d.join(queue::ticket_name(seq));
        fs::write(&path, "garbage").unwrap();
        path
    };
    let _unreadable = LeaseFd::try_lock(&junk(8), Mode::Exclusive)
        .unwrap()
        .unwrap();
    junk(9);
    eventually(LIMIT, || !queue::list(&d).unwrap()[0].live);
    // another reader's probe of a dead ticket does not make it look live
    let _probe = LeaseFd::try_lock(&d.join(queue::ticket_name(1)), Mode::Shared)
        .unwrap()
        .unwrap();
    let list = queue::list(&d).unwrap();
    let live: Vec<u64> = list.iter().filter(|l| l.live).map(|l| l.seq).collect();
    assert_eq!(live, [2, 3, 4, 5, 8]);

    let mut scopes = Vec::new();
    for bits in 1..16 {
        for t in [Timed::None, Timed::Shared, Timed::Exclusive] {
            scopes.push(scope(HostSet::new(bits).unwrap(), t));
        }
    }
    for before in 0..=10 {
        let want: Vec<Option<u64>> = scopes
            .iter()
            .map(|sc| {
                let l = list.iter().find(|l| l.seq < before && l.conflicts(sc));
                l.map(|l| l.seq)
            })
            .collect();
        assert_eq!(queue::blockers(&d, before, &scopes).unwrap(), want);
        for (sc, want) in scopes.iter().zip(want) {
            let got = queue::blockers(&d, before, &[*sc]).unwrap();
            assert_eq!(got, [want], "{sc:?} before {before}");
        }
    }
}

/// `blockers` opens no ticket past the one that settles the last scope, nor any from `before` on: shown by a name
/// that fails whoever opens it.
#[test]
fn blockers_read_no_further_than_the_first_conflicts() {
    let s = Scratch::new();
    let d = dir(&s);
    let (a, b) = (
        scope(hosts(&[0]), Timed::None),
        scope(hosts(&[1]), Timed::None),
    );
    let _first = queue::create(&d, &a).unwrap();
    std::os::unix::fs::symlink("nowhere", d.join(queue::ticket_name(2))).unwrap();
    assert!(queue::list(&d).is_err());
    assert_eq!(queue::blockers(&d, 3, &[a]).unwrap(), [Some(1)]);
    assert!(queue::blockers(&d, 3, &[b]).is_err());
    assert!(queue::blockers(&d, 3, &[a, b]).is_err());
    assert_eq!(queue::blockers(&d, 2, &[a, b]).unwrap(), [Some(1), None]);
}

#[test]
fn check_share_only_passes_an_exclusive_first_peer_conflict() {
    let both = hosts(&[0, 1]);
    let peer = scope(hosts(&[0]), Timed::None);
    let exclusive = scope(both, Timed::Exclusive);
    let local_timed = scope(hosts(&[1]), Timed::Exclusive);
    // A one-of ticket has exactly the scope of an untimed all-host ticket.
    let union = scope(both, Timed::None);
    for (older, blocker, ordinary) in [
        (vec![], None, None),
        (vec![local_timed], None, None),
        (vec![local_timed, peer], Some(2), Some(2)),
        (vec![union, exclusive], Some(1), Some(1)),
        (vec![scope(peer.hosts, Timed::Shared)], Some(1), Some(1)),
        (vec![exclusive, union, peer], None, Some(1)),
        (
            vec![local_timed, scope(peer.hosts, Timed::Exclusive), union],
            None,
            Some(2),
        ),
        (vec![scope(hosts(&[2]), Timed::Exclusive)], Some(1), None),
        (
            vec![Scope {
                shm: Shm::Fill,
                ..scope(peer.hosts, Timed::Exclusive)
            }],
            Some(1),
            Some(1),
        ),
    ] {
        let s = Scratch::new();
        let d = dir(&s);
        let _held: Vec<_> = older
            .iter()
            .map(|sc| queue::create(&d, sc).unwrap())
            .collect();
        let own = queue::create(&d, &peer).unwrap();
        assert_eq!(
            queue::check_blocker(&d, own.seq, &peer, both).unwrap(),
            blocker,
            "{older:?}"
        );
        assert_eq!(
            queue::blockers(&d, own.seq, &[peer]).unwrap(),
            [ordinary],
            "{older:?}"
        );
    }
}

#[test]
fn check_share_refuses_an_unknown_waiter_even_behind_a_timed_one() {
    let s = Scratch::new();
    let d = dir(&s);
    let all = hosts(&[0, 1]);
    let peer = scope(hosts(&[0]), Timed::None);
    let timed = queue::create(&d, &scope(all, Timed::Exclusive)).unwrap();
    let path = d.join(queue::ticket_name(2));
    fs::write(&path, "broken").unwrap();
    let junk = LeaseFd::try_lock(&path, Mode::Exclusive).unwrap().unwrap();
    let blocked = || queue::check_blocker(&d, 3, &peer, all);
    assert_eq!(blocked().unwrap(), Some(2));
    timed.leave(true);
    assert_eq!(blocked().unwrap(), Some(2));
    drop(junk);
    eventually(LIMIT, || blocked().unwrap().is_none());
    fs::remove_file(&path).unwrap();
    std::os::unix::fs::symlink("gone", &path).unwrap();
    assert!(blocked().is_err());
}
