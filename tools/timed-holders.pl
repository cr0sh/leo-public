#!/usr/bin/perl
# timed-holders.pl LOCK [--any]: pid<TAB>description per possible holder tree on macOS.
# Also embedded by leo-lock. This is a snapshot, not proof of ownership: lsof's LCK
# means a successful flock on this open file description, even after LOCK_UN. A
# process just waiting at the gate or trying a busy lock does not get that flag.
use strict;
use warnings;
use Fcntl qw(:flock O_RDONLY O_NONBLOCK);
use File::Basename qw(dirname);
use POSIX ();

my ($lock, $any) = @ARGV;
die "usage: timed-holders.pl LOCK [--any]\n" unless defined $lock && (@ARGV == 1 || (@ARGV == 2 && $any eq '--any'));
my $child;    # the running lsof or ps: it has our stderr, so a caller reading that would wait for it too
$SIG{ALRM} = sub {
    kill 'KILL', $child if $child;
    print STDERR "timed-holders: lookup timed out\n";
    POSIX::_exit(1);
};
alarm 3;
$ENV{LC_ALL} = 'C';

# Don't create a file for status, scan beside a timed run, or show our own probe.
sub scan_needed {
    my $probe;
    unless (sysopen($probe, $lock, O_RDONLY | O_NONBLOCK)) {
        return 0 if $!{ENOENT};
        die "timed-holders: open $lock: $!\n";
    }
    die "timed-holders: not a regular file: $lock\n" unless -f $probe;
    return 0 if flock($probe, LOCK_EX | LOCK_NB);
    die "timed-holders: probe $lock: $!\n" unless $!{EWOULDBLOCK};
    return 1 if $any || flock($probe, LOCK_SH | LOCK_NB);
    die "timed-holders: probe $lock: $!\n" unless $!{EWOULDBLOCK};
    return 0;
}
exit unless scan_needed();

# Compare device and inode, not lsof's rendering of a path (aliases, spaces, escapes).
my $queue = dirname($lock) . '/admission/queue';
my @paths = ($lock);
if (opendir(my $dir, $queue)) {
    push @paths, map { "$queue/$_" } grep { /^t\.\d{20}\z/ } readdir($dir);
} elsif (!$!{ENOENT}) {
    die "timed-holders: open $queue: $!\n";
}
my %file;
for my $path (@paths) {
    my ($dev, $ino) = stat($path);
    next unless defined $dev;    # a ticket can disappear
    $file{"$dev:$ino"} = $path;
}

# +fg must come AFTER -F to get flag names instead of hex. lsof also exits 1
# when just one of the named files isn't open anywhere.
$child = open(my $ls, '-|', '/usr/sbin/lsof', '-nP', '-FpfGDi', '+fg', '--', @paths) or die "timed-holders: lsof: $!\n";
my ($pid, $locked, $dev, %candidate, %ticket);
while (<$ls>) {
    $pid = $1 if /^p(\d+)/;
    $locked = 0 if /^f/;
    $locked = 1 if /^G.*\bLCK\b/;
    $dev = hex($1) if /^D(0x\w+)/;
    next unless $locked && /^i(\d+)/;
    my $path = $file{"$dev:$1"} // next;
    if ($path eq $lock) {
        $candidate{$pid} = 1;
    } elsif ($path =~ /t\.(\d+)\z/) {
        $ticket{$pid} = 0 + $1;
    }
}
close($ls) or $? == 256 or die "timed-holders: lsof failed ($?)\n";
undef $child;
unless (%candidate) {
    die "timed-holders: lock busy but no holder visible\n" if scan_needed();
    exit;
}

# A ticket may be held by a descendant that closed its inherited descriptors.
# Keep parent links for those walks, command lines only for possible holders.
$child = open(my $ps, '-|', '/bin/ps', '-axww', '-o', 'pid=,ppid=,etime=,command=') or die "timed-holders: ps: $!\n";
my (%parent, %what);
while (<$ps>) {
    next unless /^\s*(\d+)\s+(\d+)\s+([\d:-]+)\s+(.*)/;
    my ($p, $pp, $age, $cmd) = ($1, $2, $3, $4);
    $parent{$p} = $pp;
    next unless $candidate{$p};
    $cmd =~ s/[[:cntrl:]]/ /g;
    $cmd = substr($cmd, 0, 117) . '...' if length($cmd) > 120;
    $what{$p} = "pid $p, up $age, $cmd";
    $what{$p} .= ' (its starter has ended)' if $pp == 1;
}
close($ps) or die "timed-holders: ps failed ($?)\n";
undef $child;

my (%children, %queued);
my %all = (%what, %ticket);
for my $p (keys %all) {
    my ($root, %seen);
    for (my $a = $p; $a && !$seen{$a}++; $a = $parent{$a}) {
        $root = $a if exists $what{$a};
    }
    next unless $root;
    $children{$root} //= 0;
    $children{$root}++ if $p != $root && exists $what{$p};
    $queued{$root} = $ticket{$p} if exists $ticket{$p};
}
my @roots = sort { $a <=> $b } keys %children;
my $more = @roots - 8;
splice @roots, 8 if $more > 0;
for my $p (@roots) {
    my $line = $what{$p};
    $line .= " (+$children{$p} child processes)" if $children{$p};
    $line .= " (waits in the lease queue itself: ticket $queued{$p})" if exists $queued{$p};
    $line .= " (and $more more holder trees)" if $more > 0 && $p == $roots[-1];
    print "$p\t$line\n";
}
