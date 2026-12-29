import SwiftUI
import Charts

private let teal = Color(red: 0.04, green: 0.60, blue: 0.53)
func ink(_ format: String) -> Color {
    switch format {
    case "e4m3fn": return teal
    case "bf16": return .indigo
    default: return .orange
    }
}

struct Viewer: View {
    @ObservedObject var state: Store

    var body: some View {
        Group {
            if let report = state.report {
                HStack(spacing: 0) {
                    Ranking(state: state, report: report).frame(width: 308)
                    Divider()
                    ScrollView {
                        Explorer(state: state, report: report).padding(24)
                    }.background(Color(nsColor: .controlBackgroundColor).opacity(0.75))
                }.id(state.generation)
            } else {
                ContentUnavailableView("请选择报告", systemImage: "waveform.path.ecg.rectangle",
                                       description: Text("打开 report.json 或运行内置实验。"))
            }
        }
        .frame(minWidth: 976, minHeight: 644)
        .toolbar {
            ToolbarItemGroup(placement: .navigation) {
                Button { state.open() } label: { Label("打开报告", systemImage: "folder") }
                    .keyboardShortcut("o").help("打开 report.json")
                Menu {
                    Button("四层 MoE · 合成分类") { state.load(state.bundled) }
                    Button("SmolLM2-135M · 预训练模型") { state.load(state.pretrained) }
                } label: { Label("内置示例", systemImage: "book.pages").labelStyle(.titleAndIcon) }
                    .help("比较两份内置实验报告")
            }
            ToolbarItemGroup(placement: .primaryAction) {
                if state.running {
                    ProgressView().controlSize(.small)
                    Text(state.job)
                    Button { state.cancel() } label: { Label("停止", systemImage: "stop.circle") }
                        .help("停止任务，保留已保存的记录")
                }
                Button { state.setup = true } label: {
                    Label("运行实验", systemImage: "play.fill").labelStyle(.titleAndIcon)
                }.disabled(state.running).help("运行一次新的 PyTorch 低精度对照实验")
                Button { state.recover() } label: {
                    Label("恢复报告", systemImage: "clock.arrow.circlepath").labelStyle(.titleAndIcon)
                }.disabled(state.running).help("从 trace 目录恢复已经写入的检查点，需本地 Python 环境")
                Button {
                    if let url = state.file { NSWorkspace.shared.activateFileViewerSelecting([url]) }
                } label: { Label("定位", systemImage: "finder") }
                    .disabled(state.file == nil || state.isExample).help("在访达中显示报告")
                Button { state.export() } label: { Label("导出 CSV", systemImage: "square.and.arrow.up") }
                    .keyboardShortcut("e").disabled(state.report == nil).help("导出全部观测至 CSV")
            }
        }
        .sheet(isPresented: $state.setup) { Setup(state: state) }
        .alert("PrecisionScope", isPresented: Binding(get: { state.error != nil }, set: { if !$0 { state.error = nil } })) {
            Button("好") { state.error = nil }
        } message: { Text(state.error ?? "") }
    }
}

private struct Ranking: View {
    @ObservedObject var state: Store
    let report: Report

    var body: some View {
        let layers = report.ranking(state.format, state.metric, ascending: state.ascending)
        let maximum = layers.compactMap(\.mean).max() ?? 0
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 12) {
                Label(state.file == state.pretrained ? "内置示例 · 预训练语言模型" :
                        state.file == state.bundled ? "内置示例 · 合成数据" :
                        state.file?.deletingLastPathComponent().lastPathComponent ?? "本地报告",
                      systemImage: "chart.xyaxis.line")
                    .lineLimit(1).font(.callout.weight(.medium)).foregroundStyle(.secondary)
                    .help(state.file?.path ?? "")
                Text(report.meta.model.uppercased()).font(.title.bold()).lineLimit(1)
                HStack {
                    Text("\(report.meta.steps) 个检查点")
                    Text("·")
                    Text("\(report.rows.count) 条配对观测")
                }.foregroundStyle(.secondary)
                HStack {
                    Text(report.meta.scope == "single" ? "逐层干预" : "联合干预")
                    Text("·")
                    Text(report.meta.scaling == "tensor" ? "FP8 按张量缩放" : "FP8 按行缩放")
                    Spacer()
                }.font(.callout)
                if report.meta.memory != nil || report.meta.every != nil {
                    HStack {
                        if let every = report.meta.every { Text("采样间隔  \(every)") }
                        if let memory = report.meta.memory {
                            Text("·")
                            Text(memory == "shared" ? "共享权重" : "复制模型")
                        }
                    }.font(.callout).foregroundStyle(.secondary)
                }
                Divider().padding(.vertical, 2)
                Text("干预效果").font(.headline)
                Picker("格式", selection: Binding(get: { state.format }, set: { state.setFormat($0) })) {
                    ForEach(report.formats, id: \.self) { Text($0.uppercased()).tag($0) }
                }.pickerStyle(.segmented).labelsHidden()
                HStack {
                    Picker("排序指标", selection: $state.metric) {
                        ForEach(Metric.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                    }.labelsHidden()
                    Button { state.ascending.toggle() } label: {
                        Image(systemName: state.ascending ? "arrow.up" : "arrow.down")
                    }.help(state.ascending ? "切换到降序" : "切换到升序")
                }
                HStack {
                    Text("\(layers.count) 个干预位置")
                    Spacer()
                    Text("有效步骤均值")
                }.font(.caption).foregroundStyle(.secondary)
            }.padding(.horizontal, 18).padding(.vertical, 16)
            ScrollViewReader { scroll in
                ScrollView {
                    LazyVStack(spacing: 3) {
                        ForEach(layers) { layer in
                            Button { state.target = layer.id } label: {
                                VStack(alignment: .leading, spacing: 9) {
                                    HStack {
                                        Text(layer.id).font(.system(size: 12, weight: .medium, design: .monospaced))
                                            .lineLimit(1).truncationMode(.middle)
                                        Spacer()
                                        Text(state.metric.show(layer.mean)).monospacedDigit().bold()
                                    }
                                    GeometryReader { proxy in
                                        Capsule().fill(.secondary.opacity(0.12))
                                        if let value = layer.mean, maximum > 0 {
                                            Capsule().fill(ink(state.format))
                                                .frame(width: proxy.size.width * CGFloat(value/maximum))
                                        }
                                    }.frame(height: 5)
                                    if layer.valid != report.meta.steps {
                                        Text("\(layer.valid) 步有效 · \(layer.total) 步有记录").font(.caption).foregroundStyle(.secondary)
                                    }
                                }
                                .padding(10)
                                .background(RoundedRectangle(cornerRadius: 8)
                                    .fill(ink(state.format).opacity(layer.id == state.target ? 0.14 : 0)))
                                .contentShape(Rectangle())
                            }.buttonStyle(.plain).help(layer.id).id(layer.id)
                        }
                    }.padding(.horizontal, 8)
                }.onChange(of: state.target) { _, new in scroll.scrollTo(new) }
            }
            Divider()
            Text("激活对照  \(report.meta.reference.uppercased())     ·     随机种子  \(report.meta.seed)")
                .font(.callout).foregroundStyle(.secondary).padding(16)
        }.background(Color(nsColor: .windowBackgroundColor))
    }
}

private struct Explorer: View {
    @ObservedObject var state: Store
    let report: Report

    var body: some View {
        let data = report.rows.filter { $0.target == state.target }.sorted { $0.step < $1.step }
        let steps = report.checkpoints
        let trace = ModuleTrace(rows: data, format: state.format, steps: steps)
        let showMatrix = trace.hasTrace && state.showTrace
        let chosen = data.first { $0.step == state.step && $0.format == state.format }
        VStack(alignment: .leading, spacing: 16) {
            HStack(alignment: .firstTextBaseline) {
                Text(state.target).font(.system(size: 23, weight: .semibold, design: .monospaced))
                    .textSelection(.enabled).lineLimit(2).truncationMode(.middle).help(state.target)
                Spacer()
                Text("对照  \(report.meta.reference.uppercased())").foregroundStyle(.secondary)
            }
            Coverage(meta: report.meta)
            if let updates = report.meta.updates, let planned = report.meta.planned_updates,
               updates < planned {
                Label("仅包含已写入的观测。最近记录为 Step \(updates)，原计划到 Step \(planned)。",
                      systemImage: "clock.badge.exclamationmark").foregroundStyle(.orange)
            }
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    if trace.hasTrace {
                        Picker("图表", selection: $state.showTrace) {
                            Text("模块追踪").tag(true)
                            Text("指标曲线").tag(false)
                        }.pickerStyle(.segmented).labelsHidden().fixedSize()
                    } else { Text(state.metric.rawValue).font(.headline) }
                    Spacer()
                    ForEach(report.formats, id: \.self) { f in
                        Button { state.setFormat(f) } label: {
                            HStack(spacing: 5) {
                                Circle().fill(ink(f)).frame(width: 8, height: 8)
                                Text(f.uppercased()).font(.callout.weight(f == state.format ? .bold : .regular))
                            }
                        }.buttonStyle(.plain).disabled(!data.contains { $0.format == f })
                    }
                }
                if showMatrix {
                    Text("每格表示该模块在当前检查点占梯度差平方和的比例。点选色块切换步骤。")
                        .font(.callout).foregroundStyle(.secondary)
                    Heatmap(state: state, trace: trace, maxModules: report.meta.max_modules)
                } else {
                    if trace.hasTrace { Text(state.metric.rawValue).font(.headline) }
                    Text(state.metric.detail).font(.callout).foregroundStyle(.secondary)
                    Trend(metric: state.metric, data: data, steps: steps,
                          formats: report.formats, step: $state.step, selected: state.format)
                        .frame(height: 193)
                }
                Divider()
                HStack {
                    Text("Step \(state.step)").font(.system(.body, design: .monospaced).bold())
                    if steps.count > 1 {
                        Slider(value: Binding(
                            get: { Double(steps.firstIndex(of: state.step) ?? 0) },
                            set: { state.step = steps[Int($0.rounded())] }
                        ), in: 0...Double(steps.count - 1), step: 1).tint(ink(state.format))
                        .accessibilityLabel("检查点")
                    }
                    Spacer(minLength: 6)
                    Text("\(state.metric.rawValue)  \(state.metric.show(chosen.flatMap(state.metric.value)))")
                        .monospacedDigit().fontWeight(.semibold).foregroundStyle(ink(state.format))
                }
            }.padding(16).background(.background, in: RoundedRectangle(cornerRadius: 12))
                .overlay(RoundedRectangle(cornerRadius: 12).stroke(.secondary.opacity(0.16)))
            HStack {
                Text("同一步的格式对比").font(.headline)
                Spacer()
                Text("Step \(state.step)").font(.system(.callout, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            Grid(alignment: .trailing, horizontalSpacing: 14, verticalSpacing: 10) {
                GridRow {
                    Text("格式").gridColumnAlignment(.leading)
                    Text("Δ loss")
                    Text("梯度误差")
                    Text("梯度余弦")
                    Text("激活误差")
                    Text("归零比例")
                }.font(.callout).foregroundStyle(.secondary)
                ForEach(report.formats, id: \.self) { fmt in
                    let row = data.first { $0.step == state.step && $0.format == fmt }
                    GridRow {
                        Button { state.setFormat(fmt) } label: {
                            Text(fmt.uppercased()).foregroundStyle(ink(fmt)).fontWeight(.semibold)
                        }.buttonStyle(.plain).disabled(row == nil)
                        Text(number(row?.loss_delta))
                        Text(Metric.grad.show(row?.grad_rel_l2))
                        Text(number(row?.grad_cosine))
                        Text(Metric.activation.show(row?.activation_rel_l2))
                        Text(Metric.zeroed.show(row?.zeroed_fraction))
                    }.fontWeight(fmt == state.format ? .semibold : .regular)
                }
            }.monospacedDigit().frame(maxWidth: .infinity, alignment: .leading)
            Divider()
            if let row = chosen {
                HStack {
                    Text("\(state.format.uppercased())  ·  调用 \(row.calls) 次").fontWeight(.medium)
                    Spacer()
                    Text("Loss  \(number(row.loss_ref))  →  \(number(row.loss))")
                }.monospacedDigit()
                HStack {
                    Text("梯度差 L₂  \(number(row.grad_diff_l2))")
                    Spacer()
                    Text("对照梯度 L₂  \(number(row.grad_ref_l2))")
                }.monospacedDigit().foregroundStyle(.secondary)
                RouteDetails(row: row)
                if let name = row.top_param, let share = row.top_share {
                    HStack {
                        Text("贡献最高的参数")
                        Text(name).font(.system(.callout, design: .monospaced))
                            .textSelection(.enabled).lineLimit(1).truncationMode(.middle).help(name)
                        Spacer()
                        Text(String(format: "%.2f%%", share * 100)).monospacedDigit().bold()
                    }.foregroundStyle(ink(state.format))
                }
                if !row.ref_only.isEmpty || !row.test_only.isEmpty {
                    DisclosureGroup("两侧有梯度的参数集合不同") {
                        Text("仅对照组  " + row.ref_only.joined(separator: ", "))
                        Text("仅测试组  " + row.test_only.joined(separator: ", "))
                    }.textSelection(.enabled)
                }
            } else { Text("当前步骤没有此格式的观测。").foregroundStyle(.secondary) }
            Text("— 表示该步无记录或分母为零，计算均值时跳过。每个点比较相同权重和批次下的激活舍入效果。")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }
}

private struct Trend: View {
    struct Sample: Identifiable {
        let id: Measurement.Key
        let run: String
        let value: Double
    }
    let metric: Metric
    let data: [Measurement]
    let steps: [Int]
    let formats: [String]
    @Binding var step: Int
    let selected: String

    // Break curves when a measurement is missing at an observed checkpoint.
    var samples: [Sample] {
        var points: [Sample] = []
        for fmt in formats {
            let byStep = Dictionary(uniqueKeysWithValues: data.filter { $0.format == fmt }.map { ($0.step, $0) })
            var run = 0
            for step in steps {
                guard let row = byStep[step], let value = metric.value(row) else { run += 1; continue }
                points.append(Sample(id: row.id, run: "\(fmt)-\(run)", value: value))
            }
        }
        return points
    }

    var body: some View {
        let points = samples
        if points.isEmpty {
            ContentUnavailableView("没有可计算的数值", systemImage: "chart.xyaxis.line")
        } else {
            Chart {
                ForEach(points) { p in
                    LineMark(x: .value("Step", p.id.step), y: .value(metric.rawValue, p.value),
                             series: .value("Run", p.run))
                        .lineStyle(StrokeStyle(lineWidth: p.id.format == selected ? 2.6 : 1.5))
                        .foregroundStyle(ink(p.id.format))
                    PointMark(x: .value("Step", p.id.step), y: .value(metric.rawValue, p.value))
                        .symbolSize(p.id.step == step ? 48 : (steps.count > 50 ? 2 : 14))
                        .foregroundStyle(ink(p.id.format))
                }
                RuleMark(x: .value("Step", step)).foregroundStyle(.secondary)
                    .lineStyle(StrokeStyle(lineWidth: 1, dash: [3, 4]))
            }
            .chartLegend(.hidden)
            .chartXScale(domain: Double(steps.first ?? 0)...max(Double(steps.first ?? 0) + 1, Double(steps.last ?? 0)))
            .chartXAxis { AxisMarks(values: steps.count <= 12 ? steps : Array(steps.enumerated().compactMap {
                $0.offset % max(1, steps.count / 8) == 0 ? $0.element : nil
            })) }
            .chartYAxis { AxisMarks(position: .leading) { v in
                AxisGridLine()
                AxisValueLabel { if let x = v.as(Double.self) { Text(metric.show(x)) } }
            } }
            .chartXSelection(value: Binding<Int?>(get: { step }, set: { value in
                if let value {
                    step = steps.min { abs(Double($0) - Double(value)) < abs(Double($1) - Double(value)) } ?? step
                }
            }))
        }
    }
}

private final class RunOptions: ObservableObject {
    @Published var model = "moe"
    @Published var scaling = "tensor"
    @Published var reference = "fp32"
    @Published var scope = "single"
    @Published var steps = 8
    @Published var every = 1
    @Published var memory = "copy"
    @Published var seed = "17"
    @Published var headOnly = false
    @Published var maxModules = 8
    var validSeed: Int? {
        guard let value = Int(seed), value >= 0, value <= Int32.max else { return nil }
        return value
    }
    var observed: Int {
        let final = steps - 1
        return final / every + 1 + (final % every == 0 ? 0 : 1)
    }
}

private struct Setup: View {
    @ObservedObject var state: Store
    @Environment(\.dismiss) var dismiss
    @StateObject private var options = RunOptions()
    @AppStorage(Store.interpreterKey) var python = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("运行合成分类实验").font(.title2.bold())
            Text("在 CPU 上执行 PyTorch 模拟。每个检查点比较同一批次，权重沿 FP32 训练轨迹更新。").foregroundStyle(.secondary)
            Form {
                Picker("网络", selection: $options.model) {
                    Text("稀疏专家 MoE").tag("moe")
                    Text("宽 MoE · 4 个稀疏块，每块 8 个专家").tag("moe-wide")
                    Text("多层感知机 MLP").tag("mlp")
                }
                if options.model == "moe-wide" {
                    Text("宽 MoE 默认仅干预一组代表性层。").font(.callout).foregroundStyle(.secondary)
                }
                Picker("激活对照", selection: $options.reference) {
                    Text("FP32").tag("fp32"); Text("BF16").tag("bf16")
                }
                Picker("FP8 缩放", selection: $options.scaling) {
                    Text("按张量").tag("tensor"); Text("按行").tag("row")
                }
                Picker("干预", selection: $options.scope) {
                    Text("逐层").tag("single"); Text("联合").tag("joint")
                }
                Picker("内存策略", selection: $options.memory) {
                    Text("共享权重 · shared").tag("shared")
                    Text("复制模型 · copy").tag("copy")
                }
                Picker("梯度范围", selection: $options.headOnly) {
                    Text("全模型可训练参数").tag(false)
                    Text("仅分类头 · head.weight 和 head.bias").tag(true)
                }
                Stepper("每步保留贡献最高的前 \(options.maxModules) 个模块", value: $options.maxModules, in: 1...256)
                HStack {
                    Stepper("候选点  \(options.steps)", value: $options.steps, in: 1...1000)
                    Spacer()
                    Stepper("间隔  \(options.every)", value: $options.every, in: 1...1000)
                }
                Text("观测 \(options.observed) 个检查点，包含首步 0 和末步 \(options.steps - 1)。")
                    .font(.callout).foregroundStyle(.secondary)
                TextField("随机种子", text: $options.seed).textFieldStyle(.roundedBorder)
                if options.validSeed == nil { Text("随机种子应为 0 到 2147483647 的整数。").foregroundStyle(.red) }
            }
            Divider()
            Text("Python 解释器 · 需要 PyTorch").font(.headline)
            HStack {
                Text(python.isEmpty ? (Store.interpreter ?? "未找到") : python)
                    .lineLimit(1).truncationMode(.middle).font(.system(.callout, design: .monospaced))
                Spacer()
                Button("选择…") {
                    let panel = NSOpenPanel()
                    panel.message = "请选择可信的 Python 可执行文件"
                    panel.resolvesAliases = false
                    if panel.runModal() == .OK, let url = panel.url { python = url.path }
                }
                if !python.isEmpty { Button("默认") { python = "" } }
            }
            HStack {
                Spacer()
                Button("取消") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("选择位置并运行…") {
                    guard let seed = options.validSeed else { return }
                    dismiss()
                    state.run(model: options.model, scaling: options.scaling, reference: options.reference,
                              scope: options.scope, steps: options.steps, every: options.every,
                              seed: seed, memory: options.memory, maxModules: options.maxModules,
                              headOnly: options.headOnly)
                }.keyboardShortcut(.defaultAction).disabled(options.validSeed == nil)
            }.padding(.top, 10)
        }.padding(24).frame(width: 540)
    }
}
