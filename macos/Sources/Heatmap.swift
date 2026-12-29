import SwiftUI

/// The horizontal scroll view moves time and values together. Its row labels
/// stay fixed, and the surrounding vertical page handles a long module list.
struct Heatmap: View {
    @ObservedObject var state: Store
    let trace: ModuleTrace
    let maxModules: Int?

    private var previous: Int? {
        guard let i = trace.steps.firstIndex(of: state.step), i > 0 else { return nil }
        return trace.steps[i - 1]
    }

    var body: some View {
        let names = state.expandedTrace ? trace.names : Array(trace.names.prefix(7))
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 10) {
                let base = previous ?? trace.steps.first ?? state.step
                if base != state.step {
                    leader(step: base, active: false)
                    Image(systemName: "arrow.right").foregroundStyle(.tertiary)
                }
                leader(step: state.step, active: true)
            }
            if !names.isEmpty {
                let limit = maxModules.map { String($0) } ?? "K"
                HStack(alignment: .top, spacing: 8) {
                    VStack(alignment: .leading, spacing: 3) {
                        Label("模块  /  Step", systemImage: "arrow.right")
                            .font(.caption.weight(.medium)).foregroundStyle(.secondary).frame(height: 25)
                        ForEach(names, id: \.self) { name in
                            Text(name).lineLimit(1).truncationMode(.middle)
                                .font(.system(size: 12, weight: .medium, design: .monospaced))
                                .help(name).frame(height: 27).textSelection(.enabled)
                        }
                    }.frame(width: 167, alignment: .leading)
                    columns(names)
                }
                HStack(spacing: 8) {
                    Text("占比")
                    HStack(spacing: 2) {
                        Text("0%")
                        ForEach([0.0, 0.1, 0.25, 0.5, 1.0], id: \.self) { v in
                            RoundedRectangle(cornerRadius: 2).fill(fill(v)).frame(width: 15, height: 10)
                        }
                        Text("100%")
                    }
                    Spacer()
                    if trace.names.count > 7 {
                        Button(state.expandedTrace ? "收起" : "查看全部 \(trace.names.count) 个模块") {
                            state.expandedTrace.toggle()
                        }.buttonStyle(.link)
                    }
                }.font(.caption).foregroundStyle(.secondary)
                Text("按报告中各模块的最高占比排序。· 未列入该步前 \(limit) 项，— 缺测，? 未记录贡献，0 表示该步梯度差为零。")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            } else {
                Text("当前干预没有正贡献记录。切换检查点可查看观测状态。")
                    .foregroundStyle(.secondary)
            }
        }
    }

    private func leader(step: Int, active: Bool) -> some View {
        let text = trace.leaderLabel(at: step)
        return VStack(alignment: .leading, spacing: 5) {
            Text("Step \(step)    ·    占比最高的模块").font(.caption).foregroundStyle(.secondary)
            Text(text).font(.system(size: 13, weight: .semibold, design: .monospaced))
                .lineLimit(1).truncationMode(.middle).help(text).textSelection(.enabled)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 12).padding(.vertical, 10)
        .background((active ? ink(state.format) : Color.secondary).opacity(active ? 0.11 : 0.06),
                    in: RoundedRectangle(cornerRadius: 8))
    }

    private func columns(_ names: [String]) -> some View {
        GeometryReader { area in
            let width = max(63, min(108, (area.size.width - 3) / CGFloat(max(1, trace.steps.count)) - 3))
            ScrollViewReader { scroll in
                ScrollView(.horizontal) {
                    LazyHStack(alignment: .top, spacing: 3) {
                        ForEach(trace.steps, id: \.self) { step in
                            VStack(spacing: 3) {
                                Button { state.step = step } label: {
                                    Text("\(step)").font(.system(.callout, design: .monospaced).weight(.medium))
                                        .foregroundStyle(step == state.step ? Color.primary : Color.secondary)
                                        .frame(width: width, height: 25)
                                        .background(ink(state.format).opacity(step == state.step ? 0.20 : 0),
                                                    in: RoundedRectangle(cornerRadius: 4))
                                }.buttonStyle(.plain).accessibilityLabel("选择第 \(step) 步")
                                ForEach(names, id: \.self) { name in
                                    cell(name: name, step: step, width: width)
                                }
                            }
                            .overlay(RoundedRectangle(cornerRadius: 5)
                                .strokeBorder(ink(state.format).opacity(step == state.step ? 1 : 0), lineWidth: 2)
                                .allowsHitTesting(false))
                            .id(step)
                        }
                    }.padding(.bottom, 9)
                }
                .onAppear { scroll.scrollTo(state.step, anchor: .center) }
                .onChange(of: state.step) { _, new in scroll.scrollTo(new) }
            }
        }.frame(height: CGFloat(25 + 30 * names.count + 9))
    }

    // Opacity increases linearly with share on a common 0–1 scale.
    private func fill(_ value: Double) -> Color {
        ink(state.format).opacity(0.09 + 0.91 * value)
    }

    private func cell(name: String, step: Int, width: CGFloat) -> some View {
        let value = trace.cell(name, at: step)
        let text = "Step \(step) · \(name) · \(value.description)"
        return Button { state.step = step } label: {
            switch value {
            case .measured(let x):
                Text(value.text).font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .foregroundStyle(x > 0.60 && state.format != "bf16" ? Color.black : Color.primary)
                    .frame(width: width, height: 27)
                    .background(fill(x), in: RoundedRectangle(cornerRadius: 4))
            default:
                Text(value.text).font(.system(size: 14, weight: .medium)).foregroundStyle(.secondary)
                    .frame(width: width, height: 27)
                    .background(.secondary.opacity(0.06), in: RoundedRectangle(cornerRadius: 4))
            }
        }.buttonStyle(.plain).help(text).accessibilityLabel(text)
    }
}

struct Coverage: View {
    let meta: Report.Meta
    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            if let targets = meta.grad_targets {
                DisclosureGroup("梯度与贡献仅统计\(meta.coverage)") {
                    Text(targets.joined(separator: "\n"))
                        .font(.system(.callout, design: .monospaced)).textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading).padding(.vertical, 7)
                }.fontWeight(.semibold).foregroundStyle(.primary)
            } else {
                Text("梯度范围  ·  \(meta.coverage)").foregroundStyle(.secondary)
            }
        }.font(.callout)
    }
}

struct RouteDetails: View {
    let row: Measurement
    var body: some View {
        if let entries = row.route_changes, let totals = row.routing, totals.total > 0 {
            DisclosureGroup {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(entries.keys.sorted(), id: \.self) { layer in
                        if let item = entries[layer] {
                            HStack {
                                Text(layer).font(.system(.callout, design: .monospaced)).textSelection(.enabled)
                                Spacer()
                                Text("\(item.changed) / \(item.total)").monospacedDigit()
                            }
                        }
                    }
                }.padding(.top, 8)
            } label: {
                HStack {
                    Text("Top-2 专家集合改变").fontWeight(.medium)
                    Spacer()
                    Text("\(totals.changed) / \(totals.total)  个样本与路由层组合")
                        .monospacedDigit().foregroundStyle(.secondary)
                }
            }
        }
    }
}
