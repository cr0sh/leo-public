#!/usr/bin/env python3
"""Select the tests explicitly marked #[ignore = "check-long: <reason>"].

Uses ordinary Rust module paths (src/lib.rs, src/name.rs or src/name/mod.rs,
plus tests/name.rs and its modules). The actual runners must corroborate the
identities and ignored status before executing anything from the selection.
"""

import argparse
import collections
import json
import pathlib
import re
import sys


IDENT = r"(?:r#)?[A-Za-z_][A-Za-z0-9_]*"
TOKEN = re.compile(
    r'\s+|//[^\n]*|/\*|(?P<raw>(?:br|cr|r)(?P<hash>\#*)")'
    r'|(?:b|c)?"(?:\\.|[^"\\])*"|(?:b)?\'(?:\\.|[^\'\\\n])\''
    + "|" + IDENT + r"|.", re.DOTALL
)


def tokens(source):
    pos = 0
    while pos < len(source):
        m = TOKEN.match(source, pos)
        t, end = m.group(), m.end()
        if t == "/*":
            depth = 1
            while depth:
                comment = re.search(r"/\*|\*/", source[end:])
                if not comment:
                    raise ValueError("unclosed block comment")
                depth += 1 if comment.group() == "/*" else -1
                end += comment.end()
        elif not (t.isspace() or t.startswith("//")):
            if m.group("raw"):
                delim = '"' + m.group("hash")
                end = source.find(delim, end)
                if end < 0:
                    raise ValueError("unclosed raw string")
                end += len(delim)
            yield source[pos:end], pos
        pos = end


def ignored_functions(source, root_modules=None):
    """Yield (inline module path, function name, is-long). Ignore comments/strings."""
    words = list(tokens(source))
    stack = []
    pending_module = None
    attributes = []
    i = 0
    while i < len(words):
        token, pos = words[i]
        i += 1
        if token == "#" and i < len(words) and words[i][0] in ("[", "!"):
            inner = words[i][0] == "!"
            i += int(inner)
            if i >= len(words) or words[i][0] != "[":
                continue
            start = i + 1
            i = start
            depth = 1
            while i < len(words) and depth:
                depth += (words[i][0] == "[") - (words[i][0] == "]")
                i += 1
            attr = [word for word, _ in words[start:i - 1]]
            marker = attr and attr[0] in ("ignore", "cfg_attr") and any(
                re.match(r'(?:r#*)?"check-long:', w) for w in attr
            )
            line = source.count("\n", 0, pos) + 1 if marker else None
            if line is not None and (inner or not attr or attr[0] != "ignore"):
                raise ValueError(f"line {line}: use a direct check-long ignore attribute")
            if not inner:
                attributes.append((attr, line))
            continue
        if (root_modules is not None and not stack and token == "mod"
                and i + 1 < len(words) and words[i + 1][0] == ";"):
            name = words[i][0].removeprefix("r#")
            paths = [a for a, _ in attributes if a and a[0] == "path"]
            if not paths:
                root_modules.append((name, None))
            elif len(paths) == 1 and len(paths[0]) == 3 and paths[0][1] == "=":
                root_modules.append((name, json.loads(paths[0][2])))
            else:
                raise ValueError(f"ambiguous #[path] for module {name}")
        if attributes:
            ignores = [(attr, line) for attr, line in attributes if attr and (
                attr[0] == "ignore" or (attr[0] == "cfg_attr" and "ignore" in attr[1:])
            )]
            if ignores:
                # Permit visibility/qualifiers, but never cross into another item to find a fn.
                tail = [token] + [word for word, _ in words[i:i + 16]]
                item = re.match(
                    r"(?:pub(?:\s+\([^)]*\))?\s+)?(?:async\s+|unsafe\s+|const\s+)*fn\s+(" + IDENT + r")\b",
                    " ".join(tail),
                )
                long = [(attr, line) for attr, line in ignores if line is not None]
                if long:
                    attr, line = long[0]
                    if len(ignores) != 1 or len(attr) != 3 or attr[1] != "=":
                        raise ValueError(f"line {line}: ambiguous check-long ignore attribute")
                    quoted = re.fullmatch(r'r(?P<hash>#*)"(.*)"(?P=hash)|"((?:\\.|[^"\\])*)"', attr[2], re.DOTALL)
                    reason = (quoted[2] if quoted[2] is not None else quoted[3]) if quoted else ""
                    if not re.fullmatch(r"check-long:\s+\S.*", reason.strip(), re.DOTALL):
                        raise ValueError(f"line {line}: check-long requires a nonempty reason")
                    test_attr = any(
                        re.fullmatch(r"(?:\w+ : : )*test", " ".join(a[:a.index("(")] if "(" in a else a))
                        for a, _ in attributes
                    )
                    if not item or None in stack or not test_attr:
                        raise ValueError(f"line {line}: check-long marker has no module-level #[test] function")
                if item and None not in stack:
                    yield tuple(stack), item[1].removeprefix("r#"), bool(long)
            attributes.clear()
        if token == "mod" and i + 1 < len(words) and words[i + 1][0] == "{":
            pending_module = words[i][0].removeprefix("r#")
        elif token == "{":
            stack.append(pending_module)
            pending_module = None
        elif token == "}" and stack:
            stack.pop()
    if any(line is not None for _, line in attributes):
        raise ValueError("check-long marker has no function")


def integration_modules(base):
    """Roots may declare modules beside the target, not just in a same-named directory."""
    for root in sorted(base.glob("*.rs")):
        modules = []
        list(ignored_functions(root.read_text(), modules))
        for name, explicit in modules:
            sources = [base / explicit] if explicit else [base / f"{name}.rs", base / name / "mod.rs"]
            for source in sources:
                if source.is_file():
                    yield root.stem, name, source.resolve()


def test_target(base, file, integration):
    """The target and out-of-line module path for conventional Cargo/Rust layouts."""
    path = file.relative_to(base)
    parts = path.with_suffix("").parts
    if base.name == "src":
        if parts == ("main",) or parts[0] == "bin":
            return None
        return "lib", None, () if parts == ("lib",) else parts[:-1] if parts[-1] == "mod" else parts
    owners = set()
    if len(parts) == 1:
        owners.add(("test", parts[0], ()))
    elif (base / (parts[0] + ".rs")).is_file():
        modules = parts[1:-1] if parts[-1] == "mod" else parts[1:]
        owners.add(("test", parts[0], modules))
    elif (base / parts[0] / "main.rs").is_file():
        modules = () if parts[1:] == ("main",) else parts[1:-1] if parts[-1] == "mod" else parts[1:]
        owners.add(("test", parts[0], modules))
    actual = file.resolve()
    for target, module, source in integration:
        if actual == source:
            owners.add(("test", target, (module,)))
        else:
            parent = source.parent if source.name == "mod.rs" else source.with_suffix("")
            if actual.is_relative_to(parent):
                nested = actual.relative_to(parent).with_suffix("").parts
                if nested[-1] == "mod":
                    nested = nested[:-1]
                owners.add(("test", target, (module, *nested)))
    if len(owners) > 1:
        raise ValueError(f"ambiguous integration targets for module: {sorted(owners)}")
    return next(iter(owners), None)


def cargo_names(crate):
    """Read the names of the package and its conventional library target."""
    manifest = crate / "Cargo.toml"
    sections = {}
    section = None
    for line in manifest.read_text().splitlines():
        if line.lstrip().startswith("["):
            section = line.split("#", 1)[0].strip()
        if section in ("[package]", "[lib]"):
            name = re.fullmatch(r"""\s*name\s*=\s*(["'])([A-Za-z0-9_-]+)\1\s*(?:#.*)?""", line)
            if name:
                sections[section] = name[2]
    package = sections.get("[package]")
    if not package:
        raise ValueError(f"{manifest}: cannot determine the Cargo package name")
    return package, sections.get("[lib]", package.replace("-", "_"))


def scan(workspace):
    entries = collections.defaultdict(list)
    for base in sorted((workspace / "crates").glob("*/*")):
        if base.name not in ("src", "tests") or not base.is_dir():
            continue
        package, lib = cargo_names(base.parent)
        integration = list(integration_modules(base)) if base.name == "tests" else []
        for file in sorted(base.rglob("*.rs")):
            source = file.read_text()
            # No attribute to inspect in most files. Also inspect ordinary ignores for collisions.
            if "ignore" not in source:
                continue
            try:
                for modules, name, long in ignored_functions(source):
                    target = test_target(base, file, integration)
                    if target is None:
                        if long:
                            raise ValueError("unsupported test target for check-long marker")
                        continue
                    kind, target, prefix = target
                    if kind == "lib":
                        target = lib
                    full = "::".join((*prefix, *modules, name))
                    entries[(package, kind, target, full)].append((file, long))
            except ValueError as e:
                raise ValueError(f"{file.relative_to(workspace)}: {e}") from e
    selected = []
    for key, markers in sorted(entries.items()):
        if not any(long for _, long in markers):
            continue
        if len(markers) != 1:
            raise ValueError(f"ambiguous check-long test {'/'.join(key)}: " + ", ".join(str(p) for p, _ in markers))
        selected.append(key)
    return selected


def filterset(selected):
    groups = collections.defaultdict(list)
    for package, kind, target, name in selected:
        binary = package if kind == "lib" else f"{package}::{target}"
        groups[binary].append(f"test(={name})")
    return " | ".join(f"(binary_id(={binary}) & ({' | '.join(names)}))" for binary, names in groups.items()) or "none()"


def by_executable(selected):
    result = collections.defaultdict(list)
    for package, kind, target, name in selected:
        result[f"{package}/{kind}/{target}"].append(name)
    return result


def check_list(selected, listing):
    if "rust-suites" not in listing:
        raise ValueError("not a nextest test list")
    expected = {(p if k == "lib" else f"{p}::{t}", n) for p, k, t, n in selected}
    # Nextest's top-level test-count includes cases that did not match the filter.
    actual = {(binary, name): case["ignored"] for binary, suite in listing["rust-suites"].items()
              for name, case in suite.get("testcases", {}).items()
              if case["filter-match"]["status"] == "matches"}
    not_ignored = sorted(key for key, ignored in actual.items() if not ignored)
    if len(expected) != len(selected) or actual.keys() != expected or not_ignored:
        raise ValueError(f"nextest check-long selection mismatch: expected {len(selected)}, matched {len(actual)}; "
                         f"missing {sorted(expected - actual.keys())}, unexpected {sorted(actual.keys() - expected)}, "
                         f"not ignored {not_ignored}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=("nextest", "libtest", "count", "verify-nextest"))
    parser.add_argument("--workspace", type=pathlib.Path, default=pathlib.Path.cwd())
    parser.add_argument("--selection", type=pathlib.Path, help="reuse a saved libtest selection instead of rescanning")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--include", action="append", default=[])
    group.add_argument("--exclude", action="append", default=[])
    args = parser.parse_args()
    try:
        if args.selection:
            selected = [(*key.split("/", 2), name)
                        for key, names in json.loads(args.selection.read_text()).items() for name in names]
        else:
            selected = scan(args.workspace)
        selected = [e for e in selected
                    if (not args.include or e[0] in args.include) and e[0] not in args.exclude]
        if args.format == "nextest":
            print(filterset(selected))
        elif args.format == "libtest":
            print(json.dumps(by_executable(selected), sort_keys=True))
        elif args.format == "count":
            print(len(selected))
        else:
            check_list(selected, json.load(sys.stdin))
    except (OSError, ValueError, KeyError, TypeError) as e:
        parser.exit(1, f"check-long: {e}\n")


if __name__ == "__main__":
    main()
