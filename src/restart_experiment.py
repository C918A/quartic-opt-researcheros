import csv
import json
import math
import random
import statistics
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "restart_results.csv"
RESULTS = ROOT / "results" / "results.txt"
SUMMARY = ROOT / "results" / "summary.json"


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def norm(x):
    return math.sqrt(dot(x, x))


def mat_vec(A, x):
    return [dot(row, x) for row in A]


def mat_t_vec(A, x):
    return [sum(A[i][j] * x[i] for i in range(len(A))) for j in range(len(A[0]))]


def objective(x, A):
    return 0.25 * norm(mat_vec(A, x)) ** 4 + 0.5 * dot(x, x)


def gradient(x, A):
    Ax = mat_vec(A, x)
    scale = dot(Ax, Ax)
    principal = mat_t_vec(A, Ax)
    return [scale * principal[i] + x[i] for i in range(len(x))]


def grad_psi(x, kappa):
    scale = 1.0 + kappa * dot(x, x)
    return [scale * value for value in x]


def inv_grad_psi(y, kappa, n_iter=40):
    x = y.copy()
    for _ in range(n_iter):
        r2 = dot(x, x)
        a = 1.0 + kappa * r2
        g = [x[i] + kappa * r2 * x[i] - y[i] for i in range(len(x))]
        denom = a + 2.0 * kappa * r2
        xg = dot(x, g)
        x = [x[i] - (g[i] - (2.0 * kappa / denom) * xg * x[i]) / a for i in range(len(x))]
        if norm(g) < 1e-15:
            break
    return x


def adaptive_md(A, x0, delta, iterations, seed, restart_period=None):
    rng = random.Random(seed)
    kappa = 0.5
    eta0, beta, gamma, eta_max = 0.3, 0.7, 1.05, 0.5
    x = x0.copy()
    y = grad_psi(x, kappa)
    eta = eta0
    best_x = x.copy()
    best_f = objective(x, A)
    for k in range(iterations):
        if restart_period and k > 0 and k % restart_period == 0:
            x = best_x.copy()
            y = grad_psi(x, kappa)
            eta = eta0
        exact = gradient(x, A)
        grad = [exact[i] + delta * rng.gauss(0.0, 1.0) for i in range(len(x))]
        fx = objective(x, A)
        y_new = [y[i] - eta * grad[i] for i in range(len(x))]
        x_new = inv_grad_psi(y_new, kappa)
        if objective(x_new, A) <= fx:
            x, y = x_new, y_new
            eta = min(gamma * eta, eta_max)
        else:
            eta = beta * eta
        fx = objective(x, A)
        if fx < best_f:
            best_f = fx
            best_x = x.copy()
    return best_f


def percentile(sorted_values, probability):
    position = probability * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def generate_data():
    rng = random.Random(42)
    n, m = 5, 8
    A = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(m)]
    x0 = [2.0] * n
    rows = []
    for delta in [0.0, 1e-4, 1e-2]:
        for run in range(10):
            seed = 42 + run * 1000
            for method, restart_period in [("MD", None), ("MD+R", 100)]:
                final_f = adaptive_md(A, x0, delta, 600, seed, restart_period)
                rows.append({
                    "dimension": n,
                    "delta": delta,
                    "method": method,
                    "run": run,
                    "seed": seed,
                    "iterations": 600,
                    "final_f": final_f,
                })
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with DATA.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def analyze(rows):
    summary = {
        "metadata": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        }
    }
    for delta in [0.0, 1e-4, 1e-2]:
        grouped = {method: [] for method in ["MD", "MD+R"]}
        paired = {}
        for row in rows:
            if float(row["delta"]) == delta:
                value = float(row["final_f"])
                if not math.isfinite(value) or value <= 0.0:
                    raise ValueError(f"final_f должно быть конечным и положительным: {value}")
                grouped[row["method"]].append(value)
                paired.setdefault(int(row["run"]), {})[row["method"]] = value
        log_improvements = [
            math.log10(values["MD"]) - math.log10(values["MD+R"])
            for _, values in sorted(paired.items())
        ]
        boot_rng = random.Random(2026 + int(-math.log10(delta)) if delta else 2026)
        bootstrap = []
        for _ in range(5000):
            sample = [boot_rng.choice(log_improvements) for _ in log_improvements]
            bootstrap.append(statistics.median(sample))
        bootstrap.sort()
        summary[str(delta)] = {
            "runs": len(log_improvements),
            "median_MD": statistics.median(grouped["MD"]),
            "median_MD_R": statistics.median(grouped["MD+R"]),
            "median_log10_improvement": statistics.median(log_improvements),
            "ci95_log10_low": percentile(bootstrap, 0.025),
            "ci95_log10_high": percentile(bootstrap, 0.975),
            "restart_wins": sum(value > 0 for value in log_improvements),
        }
    noisy = [summary[str(delta)] for delta in [1e-4, 1e-2]]
    if all(values["ci95_log10_low"] > 0.0 and values["restart_wins"] >= 8 for values in noisy):
        summary["verdict"] = "supported"
    elif any(values["ci95_log10_high"] < 0.0 for values in noisy):
        summary["verdict"] = "refuted"
    else:
        summary["verdict"] = "open"
    return summary


def write_results(summary):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Эксперимент: адаптивный зеркальный спуск без рестартов (MD) и с рестартами каждые 100 итераций (MD+R).",
        "Задача: f(x)=1/4*||Ax||^4+1/2*||x||^2; n=5, m=8; kappa=0.5; 600 итераций; 10 пар прогонов; seed=42+1000*run.",
        f"Окружение: CPython {summary['metadata']['python']}; {summary['metadata']['platform']}.",
        "Целевая функция безразмерна; меньшее final_f лучше. Полное число строк данных: 60.",
        "Погрешность: 95% bootstrap-интервал медианы парного log10(MD/MD+R), 5000 ресэмплов пар с возвращением; положительное значение означает выигрыш MD+R.",
    ]
    for delta in ["0.0", "0.0001", "0.01"]:
        values = summary[delta]
        lines.extend([
            f"delta={delta}: runs={values['runs']}",
            f"delta={delta}: median_MD={values['median_MD']:.17e} (final_f, безразмерно)",
            f"delta={delta}: median_MD+R={values['median_MD_R']:.17e} (final_f, безразмерно)",
            f"delta={delta}: median_log10_improvement={values['median_log10_improvement']:.6f} (log10 отношения)",
            f"delta={delta}: ci95_log10=[{values['ci95_log10_low']:.6f}, {values['ci95_log10_high']:.6f}] (log10 отношения)",
            f"delta={delta}: restart_wins={values['restart_wins']} из {values['runs']} пар",
        ])
    lines.append(f"verdict={summary['verdict']} (по правилу: обе нижние границы CI95 > 0 и не менее 8 побед из 10 при ненулевом шуме)")
    RESULTS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    rows = generate_data()
    with DATA.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    summary = analyze(rows)
    write_results(summary)
    print(RESULTS.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
