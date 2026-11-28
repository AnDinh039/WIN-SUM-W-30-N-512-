"""
Thực nghiệm WIN-SUM theo 4 bước của bài báo Temporel (Shaikhha et al., SIGMOD 2024).

Bài toán FreeDatalog (Hình 8c, nửa trên):
    winsum(i, a)   :- i = 0, a = 0.
    winsum(i+1, s) :- i>=0, i<W, winsum(i,a'), vec(i+1,a), s = a + a'.
    winsum(i+1, s) :- i>=W, winsum(i,a'), vec(i+1,a1), vec(i-W+1,a2), s = a' + a1 - a2.
    query(s)       :- winsum(last, s).

Bốn biến thể cài đặt:
    2. TempoDL chưa tối ưu : giữ mọi phiên bản winsum{t}, mỗi dòng mang cả cột thời gian i
    3. Subsumption         : bỏ cột i, luật := thay cho +=, nhưng vẫn giữ mọi phiên bản winsum{t}
    4. Sub + Temp. Elim.   : chỉ còn hai ô nhớ winsum (cũ) và winsum' (mới)
Bước 1 (FreeDatalog) là đặc tả, không có gì để chạy; bước "naïve" (tính lại từ đầu mỗi vòng)
được thêm vào để đối chiếu với Hình 9.
"""
import os, random, sys, time

W = 30                       # kích thước cửa sổ, giống bài báo


def gen_vec(n, seed=0):
    random.seed(seed)
    return [random.random() for _ in range(n + 1)]   # vec(0..n)


def load_vec(path):
    """Đọc vec.csv có cột i,a (i bắt đầu từ 1). Trả về list với vec[0] = 0 (không dùng)."""
    import csv
    data = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            data[int(row["i"])] = float(row["a"])
    n = max(data)
    return [0.0] + [data[i] for i in range(1, n + 1)], n


def naive(vec, n):
    """Đánh giá ngây thơ: mỗi vòng áp dụng lại luật lên TOÀN BỘ bảng winsum."""
    winsum = {(0, 0.0)}
    for _ in range(n):
        new = set(winsum)
        for (i, a) in winsum:                       # quét lại mọi dòng đã có
            if i >= n:
                continue
            if i < W:
                new.add((i + 1, a + vec[i + 1]))
            else:
                new.add((i + 1, a + vec[i + 1] - vec[i - W + 1]))
        if new == winsum:
            break
        winsum = new
    return max(winsum)[1]


def tempodl_unopt(vec, n):
    """Bước 2: phân tầng thời gian, giữ mọi phiên bản, dòng mang cột i, luật +=."""
    versions = {0: {(0, 0.0)}}                       # winsum{0}
    for t in range(n):
        versions[t + 1] = set()                      # winsum{t+1}
        for (i, a) in versions[t]:                   # chỉ đọc phiên bản t
            if i < W:
                versions[t + 1].add((i + 1, a + vec[i + 1]))
            else:
                versions[t + 1].add((i + 1, a + vec[i + 1] - vec[i - W + 1]))
    (i, s), = versions[n]                            # winsum{last}
    return s


def tempodl_sub(vec, n):
    """Bước 3: subsumption – bỏ cột i (ngầm qua t), luật :=, vẫn giữ mọi phiên bản."""
    versions = {0: 0.0}                              # winsum{0}(s)
    for t in range(n):
        a = versions[t]
        if t < W:
            versions[t + 1] = a + vec[t + 1]
        else:
            versions[t + 1] = a + vec[t + 1] - vec[t - W + 1]
    return versions[n]


def tempodl_sub_elim(vec, n):
    """Bước 4: subsumption + temporal elimination – chỉ winsum và winsum'."""
    winsum_new = 0.0                                 # winsum'
    for t in range(n):
        winsum = winsum_new                          # winsum := winsum'
        if t < W:
            winsum_new = winsum + vec[t + 1]
        else:
            winsum_new = winsum + vec[t + 1] - vec[t - W + 1]
    return winsum_new


def measure(fn, vec, n):
    t0 = time.perf_counter()
    r = fn(vec, n)
    return r, time.perf_counter() - t0


COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # màu cố định theo biến thể
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def plot(results, path):
    """results: {tên biến thể: [(N, thời gian), ...]}. Lưu biểu đồ ra file PNG."""
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    one_size = max(len(pts) for pts in results.values()) == 1

    if one_size:                                     # một N duy nhất (chạy với CSV) -> cột ngang
        items = [(name, pts[0][1], COLORS[k]) for k, (name, pts) in enumerate(results.items()) if pts]
        n = next(pts[0][0] for pts in results.values() if pts)
        names, times, colors = zip(*items)
        ax.barh(names, times, color=colors, height=0.55)
        for y, t in enumerate(times):
            ax.text(t * 1.15, y, f"{t:.4f} s", va="center", color=INK, fontsize=10)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlim(min(times) / 2, max(times) * 6)
        ax.set_xlabel("Thời gian chạy (giây, thang log)", color=INK2)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        title = f"WIN-SUM: thời gian chạy theo biến thể (N = {n:,}, W = {W})"
    else:                                            # nhiều N -> đường, hai trục log
        for k, (name, pts) in enumerate(results.items()):
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=COLORS[k], linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1.5, label=name)
            ax.annotate(f"{name}\n{ys[-1]:.2f} s", (xs[-1], ys[-1]), xytext=(8, 0),
                        textcoords="offset points", va="center", color=INK, fontsize=9)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        all_n = sorted({x for pts in results.values() for x, _ in pts})
        ax.set_xticks(all_n)
        ax.set_xticklabels([f"{x:,}" for x in all_n])
        ax.set_xlim(all_n[0] / 1.3, all_n[-1] * 4)   # chừa chỗ cho nhãn cuối đường
        ax.minorticks_off()
        ax.set_xlabel("Kích thước dữ liệu N (thang log)", color=INK2)
        ax.set_ylabel("Thời gian chạy (giây, thang log)", color=INK2)
        ax.grid(color=GRID, linewidth=0.8)
        ax.legend(frameon=False, loc="upper left", labelcolor=INK2, fontsize=9)
        title = f"WIN-SUM: thời gian chạy theo kích thước dữ liệu (W = {W})"

    ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold", pad=14)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    fig.tight_layout()
    fig.savefig(path)
    print(f"Đã lưu biểu đồ: {path}")
    plt.show()


if __name__ == "__main__":
    csv_path = next((a for a in sys.argv[1:] if a.endswith(".csv")), None)
    if csv_path:                                     # dùng dataset có sẵn
        vec_fixed, n_fixed = load_vec(csv_path)
        sizes = [n_fixed]
    else:
        sizes = [int(x) for x in sys.argv[1:]] or [2_000, 8_000, 32_000, 128_000, 512_000]
    variants = [("Naive", naive, 8_000),  # naive bỏ qua khi N > 8000
                ("2. TempoDL unopt", tempodl_unopt, None),
                ("3. Subsumption", tempodl_sub, None),
                ("4. Sub+Elim", tempodl_sub_elim, None)]
    results = {name: [] for name, _, _ in variants}
    print(f"{'N':>8} | {'variant':<18} | {'time (s)':>10} | result")
    for n in sizes:
        vec = vec_fixed if csv_path else gen_vec(n)
        base = None
        for name, fn, limit in variants:
            if limit and n > limit:
                print(f"{n:>8} | {name:<18} | {'skipped':>10} |")
                continue
            r, dt = measure(fn, vec, n)
            if base is None:
                base = r
            assert abs(r - base) < 1e-6 * max(1, abs(base)), "kết quả khác nhau!"
            results[name].append((n, dt))
            print(f"{n:>8} | {name:<18} | {dt:>10.4f} | {r:.6f}")
        print("-" * 54)
    plot(results, os.path.join(os.path.dirname(os.path.abspath(__file__)), "winsum_time.png"))
