#!/usr/bin/perl
# Supervise one asynchronous check command. The shell can be killed with its entire process group,
# so watch its parentage from a separate session. Only the command should keep the locks open.
use strict;
use warnings;
use Fcntl qw(O_WRONLY O_CREAT O_EXCL);
use POSIX qw(setsid setpgid WNOHANG);
use Time::HiRes qw(clock_gettime CLOCK_MONOTONIC sleep);

my ($shell, $work, $kind, @cmd) = @ARGV;
my $tool_grace = 45;
my $peer_limit = 540;
my $setup_limit = 90;
my $start = clock_gettime(CLOCK_MONOTONIC);
my $deadline = $start + $peer_limit;
defined setsid() or die "check: setsid: $!\n";
exit 143 if getppid() != $shell || !-e "$work/live";
opendir(my $dir, '/dev/fd') or die "check: open /dev/fd: $!\n";
my @fds = grep { /^\d+$/ && $_ > 2 } readdir $dir;
closedir $dir;

# One token in the private work directory. Only the winner of the rename may
# decide what happens next; a missing token is never permission to recover.
my $peer = "$work/peer";
my $preparing = $kind eq 'peer';
my $token;
if ($preparing) {
    -s "$peer/filter" or die "check: missing peer selection\n";
    mkdir "$peer/preparing", 0700 or die "check: peer setup token: $!\n";
    $token = (lstat "$peer/preparing")[1] // die "check: peer setup token: $!\n";
}

my $pid = fork() // die "check: fork: $!\n";
if (!$pid) {
    defined setpgid(0, 0) or die "check: setpgid: $!\n";
    # Undo Bash's background signal dispositions except for nextest.
    $SIG{INT} = $SIG{QUIT} = 'DEFAULT' unless $kind eq 'nextest';
    exec { $cmd[0] } @cmd or die "check: exec $cmd[0]: $!\n";
}
POSIX::close($_) for @fds;

sub poll {
    my $done = waitpid($pid, WNOHANG);
    exit(($? & 127) ? 128 + ($? & 127) : $? >> 8) if $done == $pid;
    die "check: waitpid: $!\n" if $done < 0 && !$!{EINTR};
    sleep 0.05;
}

# We won before admission. Stop even a wedged transfer. Darwin reports EPERM
# for an unreaped group leader; after reaping only probe, never signal again.
sub expire_setup {
    kill 'KILL', -$pid or kill 'KILL', $pid;
    my $until = clock_gettime(CLOCK_MONOTONIC) + 2;
    my $reaped;
    while (1) {
        $reaped ||= waitpid($pid, WNOHANG) == $pid;
        last if $reaped && !kill(0, -$pid) && $!{ESRCH};
        if (clock_gettime(CLOCK_MONOTONIC) >= $until || clock_gettime(CLOCK_MONOTONIC) >= $deadline) {
            warn "check: peer setup stop not confirmed, no recovery\n";
            exit 1;
        }
        sleep 0.01;
    }
    exit 143 if getppid() != $shell || !-e "$work/live";
    if (clock_gettime(CLOCK_MONOTONIC) >= $deadline || !-s "$peer/filter"
            || ((lstat "$peer/expired")[1] // -1) != $token
            || grep { -e "$peer/$_" || -l "$peer/$_" }
                    qw(controller preparing events share.json local junit.xml metal-gate-waits gpu-stats slow)) {
        warn "check: ambiguous peer setup deadline, no recovery\n";
        exit 1;
    }
    sysopen(my $out, "$peer/local", O_WRONLY | O_CREAT | O_EXCL, 0600) or die "check: peer/local: $!\n";
    print $out "peer setup deadline ($setup_limit s)" or die "check: write peer/local: $!\n";
    close $out or die "check: close peer/local: $!\n";
    exit 0;
}

# The shell removes live on an orderly stop. getppid also catches SIGKILL, including during startup.
while (getppid() == $shell && -e "$work/live") {
    last if $kind eq 'peer' && clock_gettime(CLOCK_MONOTONIC) >= $deadline;
    if ($preparing && clock_gettime(CLOCK_MONOTONIC) >= $start + $setup_limit) {
        expire_setup() if rename "$peer/preparing", "$peer/expired";
        # A controller that already won may have a live grant. Let it settle
        # under the original overall deadline; never time it out as setup.
        last unless $!{ENOENT} && ((lstat "$peer/controller")[1] // -1) == $token;
        $preparing = 0;
    }
    poll();
}
if ($kind eq 'tools') {
    kill 'USR1', $pid;  # let the current test clean up children in other sessions
    my $until = clock_gettime(CLOCK_MONOTONIC) + $tool_grace;
    while (clock_gettime(CLOCK_MONOTONIC) < $until) {
        my $short = clock_gettime(CLOCK_MONOTONIC) + 1;
        $until = $short if getppid() != $shell && $short < $until;
        poll();
    }
} else {
    kill 'TERM', -$pid or kill 'TERM', $pid;  # possibly before setpgid
    # Give the peer controller time to settle the grant and confirm the stop;
    # nextest itself allows 1 s to stop its tests. On Darwin kill(0, -pgid)
    # sees live group members, not our unreaped child after it has exited.
    my $grace = $kind eq 'peer' ? 90 : $kind eq 'nextest' ? 1.5 : 1;
    my $until = clock_gettime(CLOCK_MONOTONIC) + $grace;
    $until = $deadline if $kind eq 'peer' && $deadline < $until;
    sleep 0.05 while clock_gettime(CLOCK_MONOTONIC) < $until && kill 0, -$pid;
}
# Keep the child unreaped until the last group signal so the ID cannot be reused. Kill first:
# even diagnostics can block or get SIGPIPE when the shell and the reader have gone away.
kill 'KILL', -$pid or kill 'KILL', $pid;
waitpid($pid, 0);
if ($kind eq 'peer' && clock_gettime(CLOCK_MONOTONIC) >= $deadline) {
    warn "check: peer infrastructure deadline ($peer_limit s); stop not confirmed, no recovery\n";
    exit 1;
}
if ($kind eq 'tools' && getppid() == $shell) {
    my $name = '(unknown)';
    if (open(my $fh, '<', "$work/active")) {
        chomp($name = <$fh> // $name);
    }
    warn "check: tool test $name still running after $tool_grace s; killed its group\n";
}
exit 143;
