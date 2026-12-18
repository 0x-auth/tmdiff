import unittest
from tmdiff.squeeze import NlmsHuberFilter

def _log(n=2000, errors=19, seed=1):
    import random
    rnd = random.Random(seed)
    at = set(rnd.sample(range(100, n), errors))
    out = []
    for i in range(n):
        ts = f"2026-12-14 10:{i // 60 % 60:02d}:{i % 60:02d}"
        if i in at:
            out.append(f"{ts} ERROR db timeout after {rnd.randint(20, 40)}s conn={rnd.randint(1, 99)}")
        else:
            out.append(f"{ts} INFO GET /api/items/{rnd.randint(1, 999)} 200 {rnd.randint(5, 90)}ms")
    return out


class TestCollapsedRunsNameWhatTheyHold(unittest.TestCase):
    """A repeated ERROR stops being surprising to the filter and gets collapsed.
    That is fine; dropping it without saying so is not."""

    def test_every_error_is_shown_or_named(self):
        lines = _log()
        ev = NlmsHuberFilter().squeeze_stream(lines)
        shown = sum(1 for e in ev if e["kind"] != "collapsed" and " ERROR " in e["text"])
        named = sum(t["count"] for e in ev if e["kind"] == "collapsed"
                    for t in e["templates"] if " ERROR " in f" {t['template']} ")
        self.assertEqual(shown + named, 19)
        for e in ev:
            if e["kind"] == "collapsed" and any(t["severe"] for t in e["templates"]):
                self.assertIn("ERROR db timeout", e["text"])

    def test_every_input_line_is_accounted_for(self):
        lines = _log()
        ev = NlmsHuberFilter().squeeze_stream(lines)
        seen = sum(1 for e in ev if e["kind"] != "collapsed")
        folded = sum(e["collapsed_count"] for e in ev if e["kind"] == "collapsed")
        self.assertEqual(seen + folded, len(lines))
        for e in ev:
            if e["kind"] == "collapsed":
                self.assertEqual(sum(t["count"] for t in e["templates"]) + e["other_count"],
                                 e["collapsed_count"])

    def test_severe_lines_survive_the_template_cap(self):
        from tmdiff.squeeze import MAX_TEMPLATES
        f = NlmsHuberFilter()
        for k in range(MAX_TEMPLATES + 10):
            f._note_collapsed(k, f"step{chr(97 + k % 26)}{chr(97 + k // 26)} ok")
            f.collapsed_run += 1
        f._note_collapsed(999, "FATAL disk full")
        f.collapsed_run += 1
        ev = f._flush_collapsed(999)
        self.assertIn("FATAL disk full", ev["text"])
        self.assertEqual(ev["other_count"], 10)



if __name__ == "__main__":
    unittest.main()
