import SwiftUI
import UniformTypeIdentifiers

@MainActor final class Store: ObservableObject {
    @Published var setup = false
    @Published var showTrace = true
    @Published var expandedTrace = false
    @Published var report: Report?
    @Published var file: URL?
    @Published var error: String?
    @Published var running = false
    @Published var job = ""
    private var child: Process?
    private var stopping = false
    @Published var target = ""
    @Published var format = "e4m3fn"
    @Published var step = 0
    @Published var metric = Metric.grad
    @Published var ascending = false
    @Published var generation = UUID()

    var bundled: URL? { Bundle.main.url(forResource: "report", withExtension: "json") }

    var pretrained: URL? { Bundle.main.url(forResource: "smollm2", withExtension: "json") }
    var isExample: Bool { file == bundled || file == pretrained }

    func load(_ url: URL?) {
        guard let url else { error = "没有找到内置报告。请打开 report.json。"; return }
        do {
            let incoming = try Report.read(url)
            let fmt = incoming.formats.contains("e4m3fn") ? "e4m3fn" : incoming.formats[0]
            let top = incoming.ranking(fmt, .grad, ascending: false)[0]
            showTrace = incoming.rows.contains { $0.module_shares != nil }
            expandedTrace = false
            report = incoming
            file = url
            format = fmt
            metric = .grad
            ascending = false
            target = top.id
            let points = incoming.rows.filter { $0.format == fmt && $0.target == target }
            step = points.max { ($0.grad_rel_l2 ?? -1) < ($1.grad_rel_l2 ?? -1) }?.step ?? 0
            generation = UUID()
        } catch is DecodingError {
            error = "无法读取报告。请选择 PrecisionScope 生成的完整 report.json 文件。"
        } catch { self.error = error.localizedDescription }
    }

    func open() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.json]
        panel.message = "打开 PrecisionScope 的 report.json"
        if panel.runModal() == .OK { load(panel.url) }
    }

    func export() {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.commaSeparatedText]
        panel.nameFieldStringValue = "measurements.csv"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do { try report?.exportCSV(to: url) }
        catch { self.error = error.localizedDescription }
    }

    func setFormat(_ fmt: String) {
        guard let report else { return }
        format = fmt
        let candidates = report.ranking(fmt, metric, ascending: ascending)
        if !candidates.contains(where: { $0.id == target }) {
            target = candidates.first?.id ?? ""
        }
    }

    static let interpreterKey = "pythonInterpreter"
    static var interpreter: String? {
        let configured = UserDefaults.standard.string(forKey: interpreterKey)
        let env = ProcessInfo.processInfo.environment["PRECISIONSCOPE_PYTHON"]
        let candidates = [configured, env].compactMap { $0 }
        if let path = candidates.first(where: { !$0.isEmpty }) { return path }
        return ["/Library/Frameworks/Python.framework/Versions/Current/bin/python3",
                "/opt/homebrew/bin/python3", "/usr/local/bin/python3", "/usr/bin/python3"]
            .first { FileManager.default.isExecutableFile(atPath: $0) }
    }

    func run(model: String, scaling: String, reference: String, scope: String, steps: Int,
             every: Int, seed: Int, memory: String, maxModules: Int, headOnly: Bool) {
        var args = ["demo", "--model", model, "--steps", "\(steps)", "--scaling", scaling,
                    "--reference", reference, "--scope", scope, "--memory", memory,
                    "--every", "\(every)", "--seed", "\(seed)", "--max-modules", "\(maxModules)"]
        if headOnly { args += ["--grad-targets", "head.weight", "head.bias"] }
        execute(args, description: "运行实验")
    }

    func recover() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.message = "请选择含 manifest.json 的 trace 目录。只恢复已保存的观测，不恢复训练。"
        panel.prompt = "选择记录"
        guard panel.runModal() == .OK, let folder = panel.url else { return }
        guard FileManager.default.fileExists(atPath: folder.appendingPathComponent("manifest.json").path) else {
            error = "没有找到 manifest.json，请选择 trace 目录。"
            return
        }
        execute(["recover", folder.path], description: "恢复报告")
    }

    func cancel() {
        guard let child, child.isRunning, !stopping else { return }
        stopping = true
        job = "正在停止…"
        child.terminate()
    }

    private func execute(_ args: [String], description: String) {
        guard !running else { return }
        guard let python = Self.interpreter, FileManager.default.isExecutableFile(atPath: python),
              let resources = Bundle.main.resourceURL else {
            error = "请为示例实验选择安装了 PyTorch 的 Python 3 解释器。"
            return
        }
        let panel = NSOpenPanel()
        panel.message = "选择保存位置，报告将写入新建的独立子目录。"
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.prompt = description
        guard panel.runModal() == .OK, let dir = panel.url else { return }
        let out = dir.appendingPathComponent("PrecisionScope-\(UUID().uuidString.prefix(8))")
        let process = Process()
        process.executableURL = URL(fileURLWithPath: python)
        process.currentDirectoryURL = resources
        process.arguments = ["-B", "-m", "precisionscope"] + args + ["--out", out.path]
        var env = ProcessInfo.processInfo.environment
        env["PYTHONPATH"] = resources.path
        process.environment = env
        let pipe = Pipe()
        process.standardError = pipe
        process.standardOutput = FileHandle.nullDevice
        do {
            try process.run()
            job = description + "…"
            child = process
            stopping = false
            running = true
            Task {
                let (ok, message) = await Task.detached {
                    let raw = pipe.fileHandleForReading.readDataToEndOfFile()
                    process.waitUntilExit()
                    return (process.terminationStatus == 0, String(decoding: raw.suffix(1500), as: UTF8.self))
                }.value
                running = false
                child = nil
                if ok { self.load(out.appendingPathComponent("report.json")) }
                else if stopping {
                    let journal = out.appendingPathComponent("trace")
                    if FileManager.default.fileExists(atPath: journal.path) {
                        NSWorkspace.shared.activateFileViewerSelecting([journal])
                    }
                } else { self.error = "\(description)未完成。\n\n\(message)" }
            }
        } catch { self.error = error.localizedDescription }
    }
}
