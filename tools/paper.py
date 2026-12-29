"""Typeset a short field guide to the verified experiments. Optional dependency: reportlab."""

from __future__ import annotations

import json
from pathlib import Path

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

BASE = Path(__file__).resolve().parents[1]
DARK = "#080f22"
INK = "#101a2b"
TEXT = "#233447"
MUTED = "#465a67"
PAPER = "#faf9f5"
LINE = "#c9d1d4"
TEAL = "#006775"
RUST = "#a13d22"
GRAPE = "#4e5083"
MINT = "#e3f1ee"
CORAL = "#ff9462"
PALE = "#b5d8ea"
COLD = "#83e8f7"
W, H = 612, 792
L, R = 47, 565
FONT_DIR = Path(reportlab.__file__).parent / "fonts"
for face, path in [
    ("Body", FONT_DIR / "Vera.ttf"),
    ("Bold", FONT_DIR / "VeraBd.ttf"),
    ("Mono", BASE / "web/fonts/plex.ttf"),
    ("Book", BASE / "web/fonts/space.ttf"),
]:
    pdfmetrics.registerFont(TTFont(face, str(path)))


def get(k):
    return json.loads((BASE / "results" / (k + ".json")).read_text())


def width(s, f, size):
    return pdfmetrics.stringWidth(s, f, size)


def txt(x, y, s, size=11, f="Body", color=INK, align=0):
    s = str(s)
    x = x - width(s, f, size) * align
    if x < 0 or x + width(s, f, size) > W + 0.01 or y > H or y < size * 0.75:
        raise ValueError(f"out of bounds {s}")
    sheet.setFillColor(HexColor(color))
    sheet.setFont(f, size)
    sheet.drawString(x, H - y, s)


def line(x, y, u, v, color=LINE, size=0.75):
    sheet.setLineWidth(size)
    sheet.setStrokeColor(HexColor(color))
    sheet.line(x, H - y, u, H - v)


def block(x, y, w, h, c):
    sheet.setFillColor(HexColor(c))
    sheet.rect(x, H - y - h, w, h, stroke=0, fill=1)


def body(s, y, *, x=L, w=R - L, size=11.1, leading=17, color=TEXT, end=730, f="Body"):
    buf = ""
    for t in s.split() + [""]:
        candidate = (buf + " " + t).strip()
        if width(candidate, f, size) > w or not t:
            txt(x, y, buf, size, f, color)
            y += leading
            buf = t
        else:
            buf = candidate
    if y - leading > end:
        raise ValueError(f"text ends at {y - leading}, limit {end}, {s[:40]}")
    return y


def brand(x, y, inverse=False):
    sheet.setLineWidth(2.8)
    col = CORAL if inverse else RUST
    sheet.setStrokeColor(HexColor(col))
    sheet.circle(x + 10, H - y + 4, 8.1, stroke=1, fill=0)
    line(x - 2, y + 1, x + 22, y - 9, DARK if inverse else PAPER, 5.8)
    line(x - 2, y + 1, x + 22, y - 9, col, 2.4)
    txt(x + 30, y, "BLACKOUT", 13, "Bold", PAPER if inverse else INK)


def start(i, kicker, title, sub):
    sheet.bookmarkPage(f"part{i}")
    sheet.addOutlineEntry(title, f"part{i}")
    block(0, 0, W, H, PAPER)
    brand(L, 44)
    txt(R, 43, kicker, 9.3, "Mono", TEAL, 1)
    line(L, 60, R, 60)
    size = min(29, 511 / width(title, "Bold", 1))
    txt(L, 103, title, size, "Bold")
    body(sub, 133, size=12, leading=17, color=MUTED, end=171)
    line(L, 744, R, 744)
    txt(L, 764, "COORDINATION LAB    /    RESEARCH NOTE 01", 8.6, "Mono", MUTED)
    txt(R, 764, f"{i:02}  /  14", 9, "Mono", INK, 1)


def heading(y, t, x=L):
    txt(x, y, t, 14.5, "Bold")


def finish():
    sheet.linkURL(
        "https://github.com/nazeeh111/Blackout", (L, H - 57, L + 138, H - 22), relative=0, thickness=0
    )
    sheet.showPage()


def bars(y, rows, top=1, left=198, stop=482, percent=True):
    for label, score, color in rows:
        txt(L, y + 4, label, 10, "Body")
        block(left, y - 6, stop - left, 10, "#e2e7e5")
        block(left, y - 6, (stop - left) * score / top, 10, color)
        txt(R, y + 4, f"{score:.2%}" if percent else f"{score:.2f}", 10.5, "Mono", INK, 1)
        y += 28


def table(y, columns, rows, dy=31):
    for i, (x, h) in enumerate(columns):
        txt(x, y, h, 8.7, "Mono", MUTED, int(i > 0))
    line(L, y + 9, R, y + 9)
    for row in rows:
        y += dy
        for i, ((x, _), value) in enumerate(zip(columns, row)):
            txt(
                x,
                y,
                value,
                10.4,
                "Mono" if i else "Body",
                TEAL if i == len(columns) - 1 else INK,
                int(i > 0),
            )
        line(L, y + 9, R, y + 9, "#d8dfdf")


def cover():
    block(0, 0, W, H, DARK)
    brand(L, 55, True)
    txt(R, 53, "RESEARCH NOTE 01     /     V1.0", 9.3, "Mono", PALE, 1)
    txt(L, 133, "One pair. Two clocks.", 43, "Bold", PAPER)
    body(
        "How two isolated pilots can beat a shared plan, and why a network operator may still prefer to change one cable.",
        171,
        size=16,
        leading=22,
        color=PALE,
        end=228,
    )
    # ImageReader keys this PDF object by content, independent of checkout path.
    plate = ImageReader(str(BASE / "docs/crossing.png"))
    sheet.drawImage(plate, 0, H - 508, width=W, height=W * 597 / 1440)
    txt(L, 558, "THE DECISION", 9.5, "Mono", CORAL)
    body(
        "Should the pilots use their only quantum resource when it is most likely to count? In one family, the optimal answer is the opposite on every signal. The hard decisions are rare. The common ones already have a perfect classical plan.",
        589,
        size=12.7,
        leading=19.2,
        color=PAPER,
        end=671,
    )
    line(L, 696, R, 696, "#364256")
    txt(L, 722, "MODEL PROOFS   /   CPU REPLAY   /   HISTORIC MEASUREMENTS", 9.2, "Mono", PALE)
    txt(L, 748, "An open-source game and research toolkit. No new processor run.", 10, "Body", PAPER)
    finish()


def game():
    start(
        2,
        "01    /    PLAY",
        "What can two manuals do?",
        "Nova sees only the row. Sol sees only the column. Each chooses up or down. The four signal pairs are equally likely.",
    )
    x = 112
    txt(x + 46, 207, "SOL   SUN", 9, "Mono", RUST, 0.5)
    txt(x + 147, 207, "SOL   MOON", 9, "Mono", RUST, 0.5)
    for i, sky in enumerate(("SUN", "MOON")):
        txt(100, 257 + i * 79, sky, 9, "Mono", TEAL, 1)
        for j in range(2):
            mismatch = i == j == 1
            xx = x + 100 * j
            yy = 220 + i * 79
            block(xx, yy, 94, 73, "#fce7d8" if mismatch else MINT)
            color = RUST if mismatch else TEAL
            for a in (0, 1):
                line(
                    xx + 26,
                    yy + 20 + a * 15,
                    xx + 68,
                    yy + 20 + (1 - a if mismatch else a) * 15,
                    color,
                    2,
                )
            txt(xx + 47, yy + 57, "SPLIT" if mismatch else "MATCH", 9, "Mono", color, 0.5)
    heading(222, "One route must fail", 332)
    body(
        "The three matches force both pilots to use the same burn for both signals. Then two moons cannot split. Changing a response moves the failure.",
        247,
        x=332,
        w=226,
        size=10.6,
        leading=15.5,
        end=332,
    )
    body(
        "A shared coin only selects a different pair of manuals. No mixture beats the best one.",
        350,
        x=332,
        w=226,
        size=10.6,
        leading=15.5,
        end=401,
    )
    bars(440, [("Best local plan", 0.75, TEAL), ("One ideal pair", 0.5 + 2**0.5 / 4, RUST)])
    heading(520, "A random answer can still be useful")
    body(
        "The pilots share an entangled pair before the flight. Nova measures at 0° or 90°. Sol measures at 45° or −45°. Each local burn is as unpredictable as a fair coin. The probability of matching is one half plus half the cosine of the angle difference.",
        549,
        end=616,
    )
    body(
        "A central simulator can draw from this distribution. The proof of advantage instead relies on the explicit local measurements and the enumeration of every classical plan. Neither pilot learns the other signal.",
        637,
        end=694,
    )
    txt(L, 722, "CHECK    python3 verify.py results/launch.witness.json", 9.1, "Mono", TEAL)
    finish()


def switch():
    d = get("switch")
    start(
        3,
        "02    /    INTERVENE",
        "Reverse one crossing",
        "The frequency of every signal pair stays fixed. A positive number asks for matching burns. A negative number asks for opposite burns.",
    )
    for left, k, lab in [(L, "cold", "A   /   CLOSED"), (310, "hot", "B   /   OPEN")]:
        world = get(k + ".witness")
        txt(left, 206, lab, 10.5, "Mono", TEAL if k == "cold" else RUST)
        for i, row in enumerate(world["matrix"]):
            for j, v in enumerate(row):
                x = left + j * 81
                y = 219 + i * 38
                block(
                    x, y, 76, 34, ("#f6ddcf" if k == "hot" else "#c4e6e0") if not (i + j) else "#e5e9e8"
                )
                txt(x + 38, y + 22, ("+" if v > 0 else "") + str(v) if v else "·", 12, "Mono", INK, 0.5)
        val = d["summary"][int(k == "hot")]
        txt(left, 359, f"Classical   {val['classical']:.4%}", 10.5, "Mono", MUTED)
        txt(left, 379, f"One pair    {val['lower']:.4%}", 10.5, "Mono", TEAL if k == "cold" else RUST)
    heading(429, "A prediction before training")
    body(
        "Remove the edited crossing. Solve twice, forcing its endpoints first to match and then to split. The edit preserves the classical score exactly when those two optima tie. Here both orientations keep 48 of 52 weighted flights safe.",
        456,
        end=512,
    )
    body(
        "Orient the graph along one optimum. A local change of measurement angles has a signed quadratic cost. A negative direction creates a gain with one pair. If all directions have nonnegative cost, a vector bound rules out a gain in any dimension. At weight 8, A is exactly on the closing threshold.",
        535,
        end=609,
    )
    heading(645, "An effect small probes miss")
    body(
        "Another dense 3 × 3 pair has a 0.4984-point gain. Restrict either network to any smaller nonempty set of rows and columns, preserving the weights, and the gap vanishes. All 96 smaller games have exact tie proofs.",
        671,
        size=10.7,
        leading=15,
        end=722,
    )
    finish()


def forecast():
    r = get("contrarian")["ideal"]
    start(
        4,
        "03    /    RESERVE",
        "Bet against the forecast",
        "The pilots send two burns each. The detector secretly scores just one from each side. A second clue arrives between burns.",
    )
    block(L, 186, 518, 187, DARK)
    txt(66, 211, "NOVA’S LOCAL SIGNAL", 9, "Mono", PALE)
    txt(285, 211, "EARLY", 9, "Mono", PALE, 0.5)
    txt(453, 211, "LATE", 9, "Mono", PALE, 0.5)
    for i, label in enumerate(["Sun", "Moon", "Star"]):
        y = 247 + i * 46
        txt(66, y + 5, label, 12, "Bold", PAPER)
        line(206, y, 532, y, "#536082", 1)
        for j, pos in enumerate([285, 453]):
            use = int(i == 2) == j
            block(pos - 63, y - 14, 126, 28, CORAL if use else "#202b43")
            txt(
                pos,
                y + 3.5,
                "40%  MEASURE" if use else "60%  ORDINARY",
                9.3,
                "Mono",
                DARK if use else PAPER,
                0.5,
            )
    body(
        "Each signal predicts its more likely deadline with 60% accuracy. But those events can always be handled by a fixed instruction. Only the less likely 40% involve a four-input conflict like the first flight. The ordering of the three signals differs between pilots.",
        407,
        end=479,
    )
    bars(
        505,
        [
            ("Best classical", r["classical"], TEAL),
            ("Fixed-time ceiling", max(r["fixed_ns"].values()), GRAPE),
            ("Learned schedule", r["score"], RUST),
            ("Analytic optimum", get("contrarian")["theory"]["quantum"], INK),
        ],
    )
    body(
        "The fixed-time control gets a hypothetical resource that may exceed quantum physics but cannot signal. We even credit it with perfect play whenever both times line up. The model assumes irreversible deadlines and fresh, independent inputs.",
        643,
        size=10.8,
        leading=16,
        end=705,
    )
    txt(L, 722, "CHECK    docs/forecast.md    /    python3 verify_extensions.py", 9, "Mono", TEAL)
    finish()


def learning():
    s = get("identification")["summary"]
    start(
        5,
        "04    /    LEARN",
        "What did the agent learn?",
        "We relabelled the two-beat game 32 times, including the signs. The table uses independent logging seeds across worlds. Each fit sees only completed flights.",
    )
    table(
        207,
        [(L, "LOGGED FLIGHTS"), (233, "MEAN SCORE"), (391, "ABOVE FIXED / 32"), (R, "UNIQUE FIT / 32")],
        [
            (f"{x['episodes']:,}", f"{x['program_mean']:.3%}", x["program_above_fixed"], x["unique"])
            for x in s
        ],
    )
    body(
        "The first learner compares 64 stopping programs and optimizes local measurements and constant burns. The first two result columns describe that learner. A frozen policy from the original labelling averages only 52.81%.",
        375,
        end=434,
    )
    heading(464, "Knowledge of the family changes the answer")
    body(
        "A second learner knows the hidden rule family. It rejects incompatible timing and sign assignments. After 64 flights, its first consistent solution achieves the ideal optimum in 30 worlds. In 27 it can prove that every admissible solution agrees on the signed support.",
        491,
        end=566,
    )
    heading(596, "A unique answer can still be wrong")
    body(
        "In 32 more worlds we filled every absent crossing with tiny traffic. After 64 trials, 19 logs still appeared to have a unique in-family explanation. A fresh 25,000-question check contradicted all 19. One should verify both the model and its performance.",
        623,
        end=700,
    )
    txt(L, 722, "DATA     results/identification.json    /    results/holdout.json", 9, "Mono", TEAL)
    finish()


def deployment():
    start(
        6,
        "05    /    DISPATCH",
        "A cable beats the ideal pair",
        "Real arrivals drive a hypothetical mesh. Launches have 4 ms. Messages need 230 ms. Older messages remain available. The last five rows count missed launches.",
    )
    table(
        208,
        [(L, "TEST PERIOD"), (430, "FUNCTIONS"), (R, "INFERENCE")],
        [
            ("Launch descriptors", "371,254", "4,311"),
            ("Two active batches", "12,351", "237"),
            ("Original classical controller", "987", "55"),
            ("Original hybrid, expected", "978.48", "54.14"),
            ("Ideal original floor, rounded down", "664.85", "19.95"),
            ("Selected classical swap", "100", "24"),
            ("Selected hybrid, expected", "100", "24"),
        ],
        dy=30,
    )
    heading(470, "What survives a stronger comparison?")
    body(
        "Even if the original controller knows the test distribution and has perfect entanglement, it cannot beat the classical swap on the Functions workload under this information model. The inference case differs. Its ideal original strategy can reach 19.96 expected misses. A classical policy given the same hindsight reaches 15 on the selected patch.",
        496,
        end=584,
    )
    body(
        "Both trained teams chose the same patch without spending pairs. Unlimited rewiring would eliminate every conflict. The simulation counts missed reservations. Actual service outages and deployment gains would require operational data.",
        613,
        end=677,
    )
    credits = "https://github.com/nazeeh111/Blackout/blob/v1.0.0/data/README.md"
    txt(L, 704, "Adapted from Microsoft Azure data under CC BY 4.0", 9.3, "Bold", TEAL)
    txt(
        L,
        722,
        "Zhang et al. (SOSP 2021) and Patel et al. (ISCA 2024)   /   Open credits and sources",
        9.1,
        "Body",
        TEAL,
    )
    sheet.linkURL(credits, (L, H - 729, R, H - 685), relative=0, thickness=0)
    finish()


def physical():
    start(
        7,
        "06    /    MEASURE",
        "What the counts say",
        "A published experiment separated two superconducting stations. We recomputed the statistic from the original four rows of outcome counts.",
    )
    z = get("hardware")["historic"]
    block(L, 193, 518, 100, DARK)
    for x, tag, val in [
        (65, "TRIALS", f"{z['shots']:,}"),
        (258, "BELL STATISTIC", f"{z['S']:.5f}"),
        (428, "SCORE", f"{z['score']:.3%}"),
    ]:
        txt(x, 220, tag, 9, "Mono", PALE)
        txt(x, 262, val, 20, "Bold", PAPER)
    heading(331, "Can those correlations help the forecast game?")
    body(
        "Fit two detector settings per side to the ideal rule, then substitute the published correlations. A shared random sign change keeps the measured correlation and restores uniform marginals. Ordinary burns still solve the frequent cases.",
        359,
        end=418,
    )
    q = get("transfer-hardware")["ideal"]["projection"]["empirical_projection"]
    bars(
        459,
        [
            ("Classical", 0.9, TEAL),
            ("Historic projection", q, RUST),
            ("Ideal timing", 0.941421356, INK),
        ],
    )
    body(
        "The projection clears the local limit by only 0.37 points. It assumes no extra loss while the qubits wait. The experiment did not run this schedule. A new test needs independent local inputs, timed readouts and a complete record of failed deliveries.",
        565,
        end=636,
    )
    body(
        "A single chip can test the exported rotations. Both settings are known to its controller, so that check cannot establish remote isolation.",
        656,
        size=10.5,
        leading=15,
        end=697,
    )
    txt(L, 722, "SOURCE   Storz et al., Nature (2023)    /    Thesis, Table 5.5", 9, "Mono", TEAL)
    finish()


def storage():
    from math import sqrt

    start(
        8,
        "07    /    STORE",
        "Can fresh pairs replace storage?",
        "Nova must answer now. Sol gets a bit at one of several equally likely later times. Can fresh pairs at every slot replace one qubit held until the call?",
    )
    block(L, 190, 518, 219, DARK)
    txt(L + 16, 213, "EXPECTED SUCCESS     /     IDEAL OPERATIONS", 9, "Mono", PALE)
    x0, x1 = 110, 534

    def X(slot):
        return x0 + (slot - 1) * (x1 - x0) / 14

    def Y(p):
        return 366 - (p - 0.75) * 1160

    d = (sqrt(2) - 1) / 4
    for v in [0.75, 0.80, 0.85]:
        y = Y(v)
        line(x0, y, x1, y, "#354562")
        txt(x0 - 9, y + 3, f"{v:.0%}", 9, "Mono", PALE, 1)
    line(x0, Y(0.75 + d), x1, Y(0.75 + d), CORAL, 2)
    txt(x1, 235, "Held pair", 9.6, "Bold", CORAL, 1)
    for j in range(1, 16):
        val = 0.75 + d / j
        if j > 1:
            line(X(j - 1), Y(0.75 + d / (j - 1)), X(j), Y(val), COLD, 1.5)
        sheet.setFillColor(HexColor(COLD))
        sheet.circle(X(j), H - Y(val), 2.4, stroke=0, fill=1)
        if j in (1, 2, 4, 8, 12, 15):
            txt(X(j) + 4, 382, str(j), 9, "Mono", PALE, 1)
    txt(x1, 337, "Independent fresh supply", 10, "Bold", COLD, 1)
    txt(x0, 399, "POSSIBLE CALL TIMES", 8.2, "Mono", PALE)
    heading(450, "A tight limit on fresh systems")
    body(
        "On ordinary instructions the pilots can win 75%. One perfectly timed pair adds 10.3553 percentage points. With independent arrivals and only classical storage at Sol, the largest possible bonus is that amount divided by the number of possible deadlines.",
        476,
        end=542,
    )
    body(
        "With 15 slots that gives 75.6904%, rounded. One held pair reaches 85.3553%. The limit allows unlimited fresh systems of any finite size and unrestricted quantum processing by Nova. A perfect pair delivered at the first possible slot suffices to attain the limit.",
        557,
        end=630,
    )
    body(
        "If the supplier routes a share on demand, the blocks are correlated or Nova gets advance knowledge of Sol’s time, the comparison changes. A real test must check those assumptions independently.",
        649,
        size=10.5,
        leading=15,
        end=707,
    )
    txt(L, 722, "PROOF   docs/memory.md     /     SCALAR CHECK   formal/Variance.lean", 9, "Mono", TEAL)
    finish()


def receiver():
    data = json.loads((BASE / "results/memory.json").read_text())
    plan = json.loads((BASE / "examples/memory/plan.json").read_text())
    run = data["audits"]["learned"]
    start(
        9,
        "08    /    CALIBRATE",
        "Finding the right deadlines",
        "Each extra slot makes a fresh supply less useful. Each extra delay gives a stored pair more time to decay. The learner chooses a trade-off from probe counts.",
    )
    block(L, 189, 518, 110, DARK)
    txt(L + 16, 211, "SELECTED SLOTS    /    100 NANOSECONDS PER STEP", 9, "Mono", PALE)
    for j in range(1, 25):
        x = L + 17 + (j - 1) * 20.3
        good = j in plan["slots"]
        block(x, 225, 16, 26, CORAL if good else "#41536c" if j <= 17 else "#1d2940")
        if j > 17:
            line(x + 1, 248, x + 15, 228, "#516283")
        if j in (1, 5, 9, 13, 17, 21, 24):
            txt(x + 3, 268, str(j), 8.7, "Mono", PAPER)
    txt(L + 16, 287, "Orange slots selected     /     Striped slots finish too late", 9, "Mono", PALE)
    heading(338, "Eight slots. A single early measurement table.")
    body(
        "The receiver fits two angles at each chosen slot. The early pilot uses the same two angles regardless of the deadline. Both policies were frozen before 8,192 new simulated attempts.",
        364,
        end=424,
    )
    bars(
        447,
        [
            ("Fitted prediction", plan["model_score"], TEAL),
            ("CPU trials", run["score"], RUST),
            ("Fresh supply ceiling", run["independent_supply_cap"], GRAPE),
            ("Uncorrected phase", data["audits"]["uncompensated"]["score"], MUTED),
        ],
    )
    body(
        f"All {run['attempts']:,} attempts count, including {run['unavailable']} unavailable pairs, {run['missing_detector_outputs']} missed detector outputs and {run['late_outputs']} late replies. The final lower bound on mean conditional performance is {run['final_mean_lower']:.2%}, assuming the stated sampling contract.",
        570,
        size=10.6,
        leading=16,
        end=625,
    )
    body(
        "What if timing leaked? Under the fresh-supply model, advance information alone would need to raise the probability of guessing the slot from 12.5% to at least 33.91% to explain that lower bound. This tests a simulation.",
        648,
        size=10.6,
        leading=15,
        end=705,
    )
    txt(
        L,
        722,
        "PROTOCOL   docs/protocol.md    /    CPU TRIALS   examples/memory/cpu.csv",
        9,
        "Mono",
        TEAL,
    )
    finish()


def clock_graph():
    from math import sqrt

    start(
        10,
        "09    /    REWIRE TIME",
        "Keep both clocks. Move the links.",
        "Each pilot sees the first beat half the time. Each other beat occurs once in eight calls. Keep those frequencies. Change which beats happen together.",
    )
    block(L, 182, R - L, 236, DARK)
    line(306, 200, 306, 400, "#374661")
    for x, label, shift in [(70, "ALIGNED", 0), (330, "CROSSED", 4)]:
        txt(x, 208, label, 9, "Mono", PALE)
        for j in range(8):
            p, q = j, (j + shift) % 8
            y1, y2 = 235 + p * 15, 235 + q * 15
            line(x + 26, y1 - 3, x + 170, y2 - 3, COLD if p < 4 else CORAL, 1.4)
            txt(x, y1, 1 if p < 4 else p - 2, 10.3, "Mono", PAPER)
            txt(x + 196, y2, 1 if q < 4 else q - 2, 10.3, "Mono", PAPER, 1)
        v = 0.75 + (sqrt(2) - 1) / (4 if not shift else 16)
        txt(x, 379, f"{v:.4%}", 18, "Bold", PAPER)
        txt(x, 400, "Best independent supply", 9.3, "Body", PALE)
    heading(456, "One bonus to spend at each time")
    body(
        "Each line represents one equally likely pairing of deadlines. Only the local label is revealed. All four copies of beat one look identical to that pilot. In the aligned clock the stations can preassign a perfect pair to every matching beat.",
        482,
        end=550,
    )
    body(
        "When crossed, the most useful independent link at the first beat can cover only one of the other pilot’s four later calls. The converse applies with the roles reversed. Two carefully placed pairs reach the ceiling, even if the source offered arbitrarily many independent systems.",
        559,
        end=636,
    )
    body(
        "One stored pair with 80% contrast wins 78.2843% in either world. It loses on the left and wins on the right. The two benchmarks allow fresh instructions for each world.",
        654,
        size=10.6,
        leading=16,
        end=703,
    )
    txt(
        L, 722, "PROOF   docs/false-dawn.md    /    DESIGN   python3 -m blackout stars", 9, "Mono", TEAL
    )
    finish()


def window_page():
    start(
        11,
        "10    /    TEST THE CALENDAR",
        "Does one delivery fit every call?",
        "A qubit delivered inside a response window can answer that call. When windows overlap, one arrival time can work for several different possible calls.",
    )
    data = get("memory")["audits"]["learned"]
    plan = json.loads((BASE / "examples/memory/plan.json").read_text())
    h = data["lookback"]["minimum_ns"]
    times = [j * plan["step_ns"] for j in plan["slots"]]
    r = plan["deadline_ns"]
    point = 470
    block(L, 183, 518, 237, DARK)
    txt(L + 17, 205, f"CPU TEST   /   {h} ns OF EARLIER ACCESS   /   {r} ns TO REPLY", 9, "Mono", PALE)

    def X(t):
        return 142 + 396 * (t + 50) / 1450

    for j, t in enumerate(times):
        y = 235 + 19 * j
        txt(119, y + 3, f"{t} ns", 9.4, "Mono", PAPER, 1)
        line(142, y, 539, y, "#344060", 0.6)
        color = CORAL if t - h <= point <= t + r else COLD
        block(X(t - h), y - 4, X(t + r) - X(t - h), 8, color)
        line(X(t), y - 5, X(t), y + 5, PAPER, 1.2)
    line(X(point), 219, X(point), 380, CORAL, 1.3)
    txt(X(point), 400, "470 ns", 10, "Mono", CORAL, 0.5)
    txt(539, 400, "White tick = call", 9.5, "Body", PALE, 1)
    heading(452, "A one-nanosecond change")
    body(
        f"The fixed-length lower confidence limit for the simulated run is {data['final_mean_lower']:.4%}. To account for it within the independent-block model, one arrival instant must reach at least three of the eight possible calls.",
        479,
        end=536,
    )
    body(
        "At 129 ns of access before the call, only two windows can overlap. At 130 ns, a delivery at 470 ns reaches the calls at 400, 500 and 600 ns. Earlier information must be classical in this comparison. Coherent relays or a linked source change the conclusion.",
        551,
        end=621,
    )
    body(
        "The planner finds a uniform distribution on disjoint windows that maximizes the margin over this bound for fixed score predictions. Its certificate prices a few instants. An independent checker can verify the optimum without repeating the search.",
        642,
        size=10.6,
        leading=16,
        end=701,
    )
    txt(
        L,
        722,
        "METHOD   docs/windows.md     /     CHECK   python3 -B verify_windows.py",
        9,
        "Mono",
        TEAL,
    )
    finish()


def instruments():
    from fractions import Fraction

    start(
        12,
        "11    /    COMPILE",
        "A signal worth ignoring",
        "A noisy pair can lose if both pilots always measure. Let either pilot give a fixed answer when the heavy route is easy. Neither pilot needs the other’s signal.",
    )
    result = get("selective")
    block(L, 182, 518, 115, DARK)
    for i, row in enumerate(result["full"]["matrix"]):
        for j, w in enumerate(row):
            txt(
                88 + 39 * j,
                214 + 28 * i,
                str(w) if w else "·",
                15,
                "Mono",
                CORAL if i < 2 and j < 2 else PAPER,
                0.5,
            )
    body(
        "The four orange routes want a Bell test. On the last signal, answer +1. A mixed route still counts, even though it wins only half the time.",
        215,
        x=232,
        w=307,
        size=11.2,
        leading=16.5,
        color=PAPER,
        end=280,
    )
    bars(
        333,
        [
            ("Ordinary optimum", float(Fraction(result["local"])), TEAL),
            ("Always measure, cap", float(Fraction(result["all_spin_upper"])), GRAPE),
            ("Selective strategy", float(Fraction(result["lower"])), RUST),
        ],
    )
    txt(L, 419, "One pair in a depolarizing model with 90% contrast.", 10, "Body", MUTED)
    heading(460, "From measured counts to a frozen program")
    obs = get("instruments")
    body(
        f"Fit a table using interleaved circuits. Keep every decision fixed and substitute the blocked counts. The projections below use {obs['total']:,} archived shots across all four schedules.",
        486,
        end=544,
    )
    table(
        561,
        [(L, "PUBLISHED QUBIT PAIR"), (405, "FROZEN SCORE"), (R, "LOCAL LIMIT")],
        [
            (name, f"{float(Fraction(info['fixed_plan_projection'])):.4%}", "94.8052%")
            for name, info in [
                ("Fez, 0 and 1", obs["transfer"]["fez"]),
                ("Torino, 40 and 41", obs["transfer"]["torino"]),
            ]
        ],
        dy=25,
    )
    body(
        "The randomized Torino table even admits an explicit simulation with shared coins. The result concerns these settings and records. Neither device was tested on the mission or ranked as a whole.",
        644,
        size=10.6,
        leading=16,
        end=701,
    )
    txt(
        L,
        722,
        "SOURCE   Pal et al., arXiv 2601.08290    /    METHOD   docs/instruments.md",
        9,
        "Mono",
        TEAL,
    )
    finish()


def delayed():
    start(
        13,
        "12    /    CHANGE THE BASELINE",
        "What do old messages buy?",
        "Allow updates when both class announcements have arrived. Exclude one block at each decision boundary. All columns count modeled misses on the same test periods as page 6.",
    )
    ordered = ("azure_fixed", "azure_swapped", "llm_fixed", "llm_swapped")
    seq = get("online")
    history = get("recency")
    table(
        209,
        [(L, "RULE"), (311, "FUNCTIONS"), (384, "SWAP"), (492, "INFERENCE"), (R, "SWAP")],
        [
            ("Frozen after validation", *[str(seq[k]["frozen"]) for k in ordered]),
            ("Online, expected", *[f"{seq[k]['misses']:.2f}" for k in ordered]),
            ("Protect last pair", *[str(history[k]["by_rule"]["anchor"]) for k in ordered]),
            ("Recent, selected", *[str(history[k]["local"]) for k in ordered]),
            ("Recent, with fees", *[f"{history[k]['hybrid']['misses']:.0f}" for k in ordered]),
        ],
        dy=29,
    )
    heading(406, "How a classical rule beats an ideal ceiling")
    body(
        "The online policy retains a longer history than the snapshot team. On the original Functions network its expected 422.59 misses beat the snapshot floor of 664.85. A simple rule protecting the last simultaneous pair of classes did better still. Validation did not pick that rule.",
        432,
        end=498,
    )
    body(
        "Give both teams that recent pair and the test frequencies. The classical optimum on the same original network drops to 285. The new ideal quantum floor is about 282.16. At the modeled noise level, even optimal use of one depolarized pair per frame cannot beat 285 on this test table.",
        524,
        end=596,
    )
    body(
        "We priced both offers and actual uses. On both traces and both network choices the selected recent-history hybrid bought no pairs. Memory and routing changes remain important competitors in any deployment test.",
        626,
        size=10.6,
        leading=16,
        end=689,
    )
    txt(
        L,
        722,
        "METHOD   docs/online.md    /    DATA   Microsoft Azure, adapted under CC BY 4.0",
        9,
        "Mono",
        TEAL,
    )
    finish()


def ending():
    start(
        14,
        "13    /    REPRODUCE",
        "Check the claims locally",
        "Run these commands in the extracted source folder. The independent scripts need Python 3.10 or newer. The make target runs the full numerical suite.",
    )
    block(L, 184, 518, 133, DARK)
    for i, t in enumerate(
        [
            "python3 -B verify.py results/hot.witness.json",
            "make verify",
            "python3 -B verify_instruments.py",
            "python3 -B verify_windows.py",
            "python3 -B verify_memory.py",
            "python3 -B -m blackout online data/example.csv",
        ]
    ):
        txt(L + 17, 205 + 19.7 * i, t, 10.7, "Mono", COLD if i == 0 else PAPER)
    body(
        "A game witness contains the matrix, a best ordinary plan, physical unit vectors and an upper certificate. The checker tests both sides without trusting the trainer. Select the Blackout logo on any page for the source.",
        349,
        end=405,
    )
    heading(440, "What to read next")
    items = [
        ("Timing models and limits", "docs/theory.md and docs/forecast.md"),
        ("All settings are necessary", "docs/all-signals.md and results/dense.json"),
        ("Workload replay and assumptions", "docs/routing.md and data/README.md"),
        ("Measurement protocol", "docs/hardware.md and examples/polarity/"),
        ("Memory and fixed supplies", "docs/memory.md and docs/protocol.md"),
        ("Related work and limitations", "docs/research.md and docs/verification.md"),
    ]
    for i, (text, ref) in enumerate(items):
        y = 472 + i * 27
        line(L, y - 16, R, y - 16)
        txt(L, y, text, 10.1, "Body", INK)
        txt(R, y, ref, 8.75, "Mono", TEAL, 1)
    body(
        "Blackout is research software. These findings await external replication. The comparisons are conditional on the specified information, resource and timing models. The open question is whether a real network can preserve an advantage after the best practical classical changes.",
        646,
        size=10.7,
        leading=15,
        end=720,
    )
    finish()


def main():
    global sheet
    (BASE / "dist").mkdir(exist_ok=True)
    sheet = Canvas(
        str(BASE / "dist/Blackout-Research.pdf"), pagesize=(W, H), invariant=1, pageCompression=1
    )
    sheet.setTitle("Blackout — One pair. Two clocks.")
    sheet.setAuthor("Blackout contributors")
    sheet.setSubject("Coordination limits, quantum strategies and trace-driven controls")
    for task in (
        cover,
        game,
        switch,
        forecast,
        learning,
        deployment,
        physical,
        storage,
        receiver,
        clock_graph,
        window_page,
        instruments,
        delayed,
        ending,
    ):
        task()
    sheet.save()


if __name__ == "__main__":
    main()
