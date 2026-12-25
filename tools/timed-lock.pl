#!/usr/bin/perl
# perl tools/timed-lock.pl LOCK CMD...: runs CMD holding the timed-run lock LOCK (timed.lock in Leo's state dir) shared;
# tools/check.sh runs its steps under it. A timed-exclusive `leoctl acquire` takes it exclusively; the protocol is in
# crates/leo-lock/src/timed.rs. A check side without leoctl: the installed leoctl is whichever tree synced last.
# - The lock is held on an fd CMD and all its children inherit (exec, no fork): it is held until every one of
#   them has exited, whatever way they end.
#   A monitor would change CMD's signal and exit handling. Waiters and `leoctl status` name possible holders instead.
#   Never start a daemon under this lock. For an unrelated daemon only, discard the inherited descriptors and markers:
# env -u LEO_TIMED_LOCK -u LEO_LEASE -u LEO_LEASE_OFFER -u LEO_GPU_LOCK perl -MPOSIX -e 'for (glob "/dev/fd/*") { POSIX::close($1) if m{/(\d+)$} && $1 > 2 } exec { $ARGV[0] } @ARGV or die "$ARGV[0]: $!\n"' CMD...
# - A waiting acquire holds LOCK.gate exclusively: a new holder waits for the gate (shared), so runs go first.
# - Every wait is a loop of non-blocking tries. Measured on macOS 27.3 (2026-12-23): of several processes blocked in
#   flock(LOCK_SH) behind an exclusive holder, only the first gets the lock at the release, the next when the first
#   releases it, and so on. The builds then run one after the other, and those still asleep hold the gate, so the next
#   timed request waits for them all; waiters that poll all get the lock at once. No handler is installed: a signal
#   ends the wait at once. The first line of a wait is printed once, then a reminder every minute.
#   - The gate every 1 ms: a granted timed request frees it, and the next queued one tries it exclusively within its own
#     20 ms poll (crates/leo-lock/src/admission.rs). If the check loses that race it waits for one more whole lease: in a
#     simulation of 200 grants (2026-12-23) the check came first 109 times at 20 ms and 196 times at 1 ms.
#   - LOCK every 20 ms, with the gate still held shared: no new timed-exclusive request gets in between.
#   - After a second and at each reminder a short lookup can miss a turn at the gate; it skips lsof during a timed run.
# - Nested (LEO_TIMED_LOCK=held and the lock held): takes nothing only after the checks below.
#   A stale marker with the lock free takes the lock when not under a lease.
# - Under a lease (LEO_LEASE set): without the lease's timed lock (LEO_TIMED_LOCK not held) refused before anything
#   is taken, because a check would take the timed lock after the lease's GPU locks. With it, the lease must still
#   prove itself: `leoctl lease verify --check LOCK` (from PATH: the tree that granted the lease) checks the
#   inherited descriptors and that LOCK is the lease's timed lock; a failure, or no leoctl, refuses before anything
#   is taken.
# - Not under a lease, the marker is trusted only with no lease epoch in LOCK's state dir (its directory): no journal
#   (`epoch/journal`), not one of `epoch/` and `epoch-private/` alone, no symbolic link at `lock` or `dfly2-lock`, no
#   lease directory (`lease/`, a remote host's witness of an epoch), and nothing there that cannot be looked at.
#   Otherwise a holder of LOCK may be another lease's: refused before anything is taken.
#   Without a lease the wrapper never runs leoctl.
# CMD gets LEO_TIMED_LOCK=held. Exit: CMD's (exec), or nonzero when the lock cannot be taken or CMD cannot run.
use strict;
use warnings;
use Fcntl qw(:flock F_SETFD);
use Time::HiRes qw(clock_gettime CLOCK_MONOTONIC);
use File::Basename qw(dirname);

# Why a lease epoch may stand in the state dir `$state` (undef: proven none); see the header.
sub epoch_state {
    my ($state) = @_;
    my %here;
    for my $name ('epoch', 'epoch-private', 'epoch/journal', 'lease', 'lock', 'dfly2-lock') {
        if (lstat("$state/$name")) {
            return "$state/$name is a symbolic link" if -l _ && ($name eq 'lock' || $name eq 'dfly2-lock');
            $here{$name} = 1;
        } elsif (!$!{ENOENT}) {
            return "$state/$name: $!";
        }
    }
    return "$state/epoch/journal stands" if $here{'epoch/journal'};
    return "$state/lease stands" if $here{'lease'};
    return "only one of $state/epoch and $state/epoch-private stands" if ($here{epoch} // 0) != ($here{'epoch-private'} // 0);
    return undef;
}

my ($lock, @cmd) = @ARGV;
die "usage: timed-lock.pl LOCK CMD...\n" unless defined $lock && @cmd;
my $marked = ($ENV{LEO_TIMED_LOCK} // '') eq 'held';
if (defined $ENV{LEO_LEASE}) {
    if (!$marked) {
        print STDERR "timed-lock: a check under a lease needs the lease's timed lock\n";
        exit 1;
    }
    no warnings 'exec';
    if (system({'leoctl'} 'leoctl', 'lease', 'verify', '--check', $lock) != 0) {
        print STDERR "timed-lock: the lease does not verify for a check (leoctl lease verify --check)\n";
        exit 1;
    }
} elsif ($marked) {
    my $why = epoch_state(dirname($lock));
    if (defined $why) {
        print STDERR "timed-lock: LEO_TIMED_LOCK=held is not trusted without a lease while a lease epoch may stand ($why)\n";
        exit 1;
    }
}

my ($since, $remind);    # when the wait began (undef: no wait yet) and when to say so again: one clock for both locks
my $lookup;

# Advisory only. A failed helper must not keep CMD from running.
sub report_holders {
    my $helper = dirname($0) . '/timed-holders.pl';
    open(my $rows, '-|', $^X, $helper, $lock) or return;
    while (<$rows>) {
        print STDERR "the timed lock may be held by $1\n" if /^\d+\t(.+)/;
    }
    close($rows);
}

# Takes `$path` (open as `$h`) shared, trying every `$poll` seconds; see the header.
sub take_shared {
    my ($h, $path, $poll) = @_;
    until (flock($h, LOCK_SH | LOCK_NB)) {
        die "timed-lock: flock $path: $!\n" unless $!{EWOULDBLOCK} || $!{EINTR};
        my $now = time;
        if (!defined $since) {
            print STDERR "waiting for a timed run ($lock)\n";
            ($since, $remind) = ($now, $now + 60);
            $lookup = clock_gettime(CLOCK_MONOTONIC) + 1;
        } elsif ($now >= $remind) {
            my $waited = $now - $since;
            print STDERR "still waiting for a timed run ($lock) ($waited s so far)\n";
            $remind = $now + 60;
            report_holders();
            undef $lookup;
        } elsif (defined $lookup && clock_gettime(CLOCK_MONOTONIC) >= $lookup) {
            report_holders();
            undef $lookup;
        }
        select(undef, undef, undef, $poll);
    }
}

open(my $fh, '>>', $lock) or die "timed-lock: open $lock: $!\n";
my $nested = ($ENV{LEO_TIMED_LOCK} // '') eq 'held' && !flock($fh, LOCK_EX | LOCK_NB);
if ($nested) {
    close($fh);
} else {
    # A successful stale-marker probe leaves lsof's LCK set even after LOCK_UN. Wait on a fresh description.
    open($fh, '>>', $lock) or die "timed-lock: reopen $lock: $!\n" if $marked;
    open(my $gate, '>>', "$lock.gate") or die "timed-lock: open $lock.gate: $!\n";
    take_shared($gate, "$lock.gate", 0.001);
    take_shared($fh, $lock, 0.02);
    close($gate);
    # Until now both descriptors were close-on-exec, so even a surviving diagnostic can't hold up a grant.
    fcntl($fh, F_SETFD, 0) or die "timed-lock: inherit $lock: $!\n";
    $ENV{LEO_TIMED_LOCK_FD} = fileno($fh);    # check-share verifies the description, not the marker
}
$ENV{LEO_TIMED_LOCK} = 'held';
exec { $cmd[0] } @cmd or die "timed-lock: cannot run $cmd[0]: $!\n";
