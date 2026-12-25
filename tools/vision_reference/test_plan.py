"""Pure-python check: an independent port of the snapshot's grid planning matches fixtures/plan.json.
Run: python3 -m unittest tools/vision_reference/test_plan.py  (no torch, no weights)."""
import json, math, os, unittest

P, R, MAXTOK, MINPX = 14, 3, 1024, 295936
HERE = os.path.dirname(os.path.abspath(__file__))


def ntok(h, w):
    return h * (w + 1) + 2


def grid(bh, bw):
    return math.ceil((bh // P) / R), math.ceil((bw // P) / R)


def solve(h, w):
    r = h / w
    mw = math.sqrt((MAXTOK - 2) / r + 0.25) - 0.5
    mh = mw * r
    cell = P * R
    if mw < 1.0:
        return (MAXTOK - 2) // 2 * cell, cell
    if mh < 1.0:
        return cell, (MAXTOK - 3) * cell
    beta = min(math.floor(mw) * cell / w, math.floor(mh) * cell / h)
    return math.floor(h * beta / P) * P, math.floor(w * beta / P) * P


def plan(w, h):
    if 0 < w * h < MINPX:
        ratio = (MINPX / (w * h)) ** 0.5
        w, h = int(w * ratio), int(h * ratio)
    bw, bh = math.ceil(w / P) * P, math.ceil(h / P) * P
    nh, nw = grid(bh, bw)
    if ntok(nh, nw) > MAXTOK:
        bh, bw = solve(h, w)
        nh, nw = grid(bh, bw)
        assert ntok(nh, nw) <= MAXTOK
    return nh, nw, bh, bw


class PlanTest(unittest.TestCase):
    def test_fixture(self):
        d = json.load(open(os.path.join(HERE, "fixtures", "plan.json")))
        self.assertEqual(d["config"]["vision_max_n_token"], MAXTOK)
        for r in d["plans"]:
            self.assertEqual(plan(r["width"], r["height"]), (r["n_llm_h"], r["n_llm_w"], r["padded_height"], r["padded_width"]), r)
            self.assertEqual(ntok(r["n_llm_h"], r["n_llm_w"]), r["n_tokens"])
            self.assertLessEqual(r["n_tokens"], MAXTOK)


if __name__ == "__main__":
    unittest.main()
