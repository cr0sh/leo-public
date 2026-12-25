#!/usr/bin/perl
# perl tools/check-lock.pl LOCK CMD...: runs CMD holding the single-flight lock LOCK (check.lock in Leo's state dir)
# exclusively, so full checks (tools/check.sh) run one at a time on a host. check.sh takes it before the timed-run lock
# (tools/timed-lock.pl, timed.lock in the same dir), so a check that is refused or waits here holds neither the
# timed-run lock nor a GPU lock.
# - The lock is held on an fd CMD and all its children inherit (exec, no fork): it is held until every one of them has
#   exited, whatever way they end, and the kernel then releases it. A leftover file is harmless. The holder writes one
#   line into it (pid, directory, UTC start) for the message of a check that finds it taken.
# - Taken: refused at once (exit 75) with that line and what to do. With LEO_CHECK_WAIT=1 the check waits for it
#   instead (queued; a checker that runs checks one after the other sets it), by a non-blocking try every 20 ms, as
#   timed-lock.pl does, and says so again every minute. Several waiting checks go in no fixed order.
#   A caller that already holds the timed-run lock, a GPU lock or a lease (LEO_TIMED_LOCK=held, LEO_GPU_LOCK=held or
#   LEO_LEASE in its environment) is refused at once whatever LEO_CHECK_WAIT says: waiting would take this lock after
#   those (order: check, timed, GPU).
# - Re-entry (LEO_CHECK_LOCK=held, set by this wrapper, and LOCK held by anyone): takes nothing. A stale marker with
#   the lock free takes the lock.
# - Under a lease (LEO_TIMED_LOCK=held and timed.lock next to LOCK held exclusively, by anyone): takes
#   nothing, so a check there never waits for, or is refused by, a check queued behind that lease. timed-lock.pl
#   then decides as before (under a lease it verifies the lease). A stale marker, or timed.lock only held shared
#   (inside another check), does not count.
# The probes never take a lock they do not keep, except a shared probe of timed.lock (released at once; a concurrent
# exclusive try retries) and, in --verify, a shared probe of LOCK.
# CMD gets LEO_CHECK_LOCK=held when the lock is held for it, and LEO_CHECK_LOCK_WAIT, the seconds it waited (0 when it
# did not). Exit: CMD's (exec), 75 when refused, 1 when the lock cannot be taken or CMD cannot run.
#
# perl tools/check-lock.pl --verify LOCK: exits 0 when the caller runs under the lock (re-entry or nested as above),
# else prints why and exits 1; tools/check-run.sh asks it before anything else.
use strict;
use warnings;
use Fcntl qw(:flock);
use Cwd qw(getcwd);
use File::Basename qw(dirname);
use POSIX qw(strftime);

my $verify = @ARGV && $ARGV[0] eq '--verify';
shift @ARGV if $verify;
my ($lock, @cmd) = @ARGV;
die "usage: check-lock.pl LOCK CMD... | check-lock.pl --verify LOCK\n" unless defined $lock && ($verify ? !@cmd : @cmd);
my $timed = dirname($lock) . '/timed.lock';

# Whether `$path` is held in a mode that excludes a shared take, by anyone; a shared probe, released at once. A file
# that cannot be opened is not held.
sub held_exclusively {
    my ($path) = @_;
    open(my $fh, '<', $path) or return 0;
    my $free = flock($fh, LOCK_SH | LOCK_NB);
    close($fh);
    return !$free;
}

# The line of the check that holds LOCK, fit to print.
sub holder {
    my $line = '';
    if (open(my $r, '<', $lock)) {
        $line = <$r> // '';
        close($r);
    }
    chomp $line;
    return $line =~ /^[^\x00-\x1f\x7f]{1,400}$/ ? $line : 'holder unknown';
}

sub run {
    my ($held, $waited) = @_;
    $ENV{LEO_CHECK_LOCK} = 'held' if $held;
    $ENV{LEO_CHECK_LOCK_WAIT} = $waited;
    exec { $cmd[0] } @cmd or die "check-lock: cannot run $cmd[0]: $!\n";
}

# Under acquire or a lease: the timed-run lock held exclusively and the marker set.
my $under_run = ($ENV{LEO_TIMED_LOCK} // '') eq 'held' && held_exclusively($timed);

if ($verify) {
    exit 0 if $under_run;
    exit 0 if ($ENV{LEO_CHECK_LOCK} // '') eq 'held' && held_exclusively($lock);
    print STDERR "check-lock: not running under the single-flight check lock ($lock); run the full check with tools/check.sh\n";
    exit 1;
}
run(0, 0) if $under_run;

$^F = 1 << 20;    # files opened from here on stay open across exec
open(my $fh, '+>>', $lock) or die "check-lock: open $lock: $!\n";
if (!flock($fh, LOCK_EX | LOCK_NB)) {
    # taken: a re-entry with the marker takes nothing
    if (($ENV{LEO_CHECK_LOCK} // '') eq 'held') {
        close($fh);
        run(0, 0);
    }
    my $holder = holder();
    my @holds = grep { defined } (
        ($ENV{LEO_TIMED_LOCK} // '') eq 'held' ? 'LEO_TIMED_LOCK=held' : undef,
        ($ENV{LEO_GPU_LOCK} // '') eq 'held'   ? 'LEO_GPU_LOCK=held'   : undef,
        defined $ENV{LEO_LEASE}                ? 'LEO_LEASE'           : undef,
    );
    if (@holds) {
        print STDERR "check-lock: another full check is running ($holder), and this one may not wait for it: it runs with "
          . "the timed-run lock, a GPU lock or a lease held (" . join(', ', @holds) . "), and the lock order is check, "
          . "timed, GPU, so LEO_CHECK_WAIT is ignored. Run it after that check ends, or outside the run that holds them.\n";
        exit 75;
    }
    if (($ENV{LEO_CHECK_WAIT} // '') ne '1') {
        print STDERR "check-lock: another full check is running ($holder); full checks run one at a time on this host. "
          . "Wait for it, or set LEO_CHECK_WAIT=1 to queue behind it; a checker that queues checks should run this one.\n";
        exit 75;
    }
    print STDERR "waiting for another full check ($holder)\n";
    my $t0 = time;
    my $remind = $t0 + 60;
    until (flock($fh, LOCK_EX | LOCK_NB)) {
        die "check-lock: flock $lock: $!\n" unless $!{EWOULDBLOCK} || $!{EINTR};
        my $now = time;
        if ($now >= $remind) {
            my ($by, $waited) = (holder(), $now - $t0);
            print STDERR "still waiting for another full check ($by) ($waited s so far)\n";
            $remind = $now + 60;
        }
        select(undef, undef, undef, 0.02);
    }
    write_holder($fh);
    run(1, time - $t0);
}
write_holder($fh);
run(1, 0);

sub write_holder {
    my ($h) = @_;
    my $dir = getcwd() // '?';
    # A single check-share try across all descendants: they share this open
    # description's offset. Only one can read the final newline (leo-lock/timed.rs).
    # A failed holder write leaves the check local. Other readers open their own fd.
    delete $ENV{LEO_CHECK_LOCK_FD};
    my $line = sprintf("pid %d, %s, since %s\n", $$, $dir, strftime('%Y-%m-%dT%H:%M:%SZ', gmtime));
    return unless truncate($h, 0) && (syswrite($h, $line) // 0) == length($line);
    $ENV{LEO_CHECK_LOCK_FD} = fileno($h) if defined sysseek($h, -1, 2);
}
