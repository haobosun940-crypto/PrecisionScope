import Foundation

/// Module rankings are fixed across the entire timeline. Missing entries never
/// participate in arithmetic, including when a module leaves the reported top K.
struct ModuleTrace {
    enum Cell: Equatable {
        case measured(Double), zeroDifference, unlisted, missing, unavailable
        var text: String {
            switch self {
            case .unlisted: return "·"
            case .missing: return "—"
            case .unavailable: return "?"
            case .zeroDifference: return "0"
            case let .measured(x):
                return x < 0.001 ? "<0.1%" : String(format: "%.1f%%", 100*x)
            }
        }
        var description: String {
            switch self {
            case .unlisted: return "该步未列入报告的前 K 项，贡献未知"
            case .missing: return "该位置和格式在此步无观测"
            case .unavailable: return "此条观测未记录模块贡献"
            case .zeroDifference: return "该步梯度差为零，所有模块均无贡献"
            case let .measured(x): return "梯度差平方和占比 " + String(format: "%.6g%%", x*100)
            }
        }
    }

    let names: [String]
    let steps: [Int]
    private let byStep: [Int: Measurement]
    let hasTrace: Bool

    init(rows: [Measurement], format: String, steps: [Int]) {
        self.steps = steps
        let group = rows.filter { $0.format == format }
        byStep = Dictionary(uniqueKeysWithValues: group.map { ($0.step, $0) })
        hasTrace = group.contains { $0.module_shares != nil }
        var peak: [String: Double] = [:]
        for row in group {
            for (name, share) in row.module_shares ?? [:] {
                peak[name] = max(share, peak[name, default: 0])
            }
        }
        names = peak.keys.sorted { a,b in
            peak[a] == peak[b] ? a < b : peak[a]! > peak[b]!
        }
    }

    func cell(_ name: String, at step: Int) -> Cell {
        guard let row = byStep[step] else { return .missing }
        guard let shares = row.module_shares else { return .unavailable }
        if shares.isEmpty { return .zeroDifference }
        guard let share = shares[name] else { return .unlisted }
        return .measured(share)
    }

    func leader(at step: Int) -> (name: String, share: Double)? {
        guard let shares = byStep[step]?.module_shares, let maximum = shares.values.max(),
              let name = shares.filter({ $0.value == maximum }).keys.min() else { return nil }
        return (name, maximum)
    }

    func leaderLabel(at step: Int) -> String {
        if let top = leader(at: step) {
            let tied = byStep[step]?.module_shares?.values.filter({ $0 == top.share }).count ?? 0
            return (tied > 1 ? "并列  " : "") + top.name + "   " + Metric.grad.show(top.share)
        }
        guard let row = byStep[step] else { return "没有该步观测" }
        return row.module_shares == nil ? "未记录模块贡献" : "梯度差为零"
    }
}
