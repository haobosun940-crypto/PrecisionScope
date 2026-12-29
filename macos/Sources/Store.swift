import SwiftUI
import UniformTypeIdentifiers

@MainActor final class Store: ObservableObject {
    @Published var setup = false
    @Published var report: Report?
    @Published var file: URL?
    @Published var error: String?
    @Published var running = false
    @Published var target = ""
    @Published var format = "e4m3fn"
    @Published var step = 0
    @Published var metric = Metric.grad
    @Published var ascending = false
    @Published var generation = UUID()

    var bundled: URL? { Bundle.main.url(forResource: "report", withExtension: "json") }

    func load(_ url: URL?) {
        guard let url else { error = "没有找到内置报告。请打开 report.json。"; return }
        do {
            let incoming = try Report.read(url)
            let fmt = incoming.formats.contains("e4m3fn") ? "e4m3fn" : incoming.formats[0]
            let top = incoming.ranking(fmt, .grad, ascending: false)[0]
            report = incoming
            file = url
            format = fmt
            metric = .grad
            ascending = false
            target = top.id
            step = incoming.rows.filter { $0.format == fmt && $0.target == target }.map(\.step).max() ?? 0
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

    func run(model: String, scaling: String, reference: String, scope: String, steps: Int) {
        guard !running else { return }
        guard let python = Self.interpreter, FileManager.default.isExecutableFile(atPath: python),
              let resources = Bundle.main.resourceURL else {
            error = "请为示例实验选择安装了 PyTorch 的 Python 3 解释器。"
            return
        }
        let panel = NSOpenPanel()
        panel.message = "选择保存位置，实验会创建独立的子目录。"
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.prompt = "保存并运行"
        guard panel.runModal() == .OK, let dir = panel.url else { return }
        let out = dir.appendingPathComponent("PrecisionScope-\(UUID().uuidString.prefix(8))")
        let process = Process()
        process.executableURL = URL(fileURLWithPath: python)
        process.currentDirectoryURL = resources
        process.arguments = ["-B", "-m", "precisionscope", "demo", "--out", out.path,
                             "--model", model, "--steps", "\(steps)", "--scaling", scaling,
                             "--reference", reference, "--scope", scope]
        var env = ProcessInfo.processInfo.environment
        env["PYTHONPATH"] = resources.path
        process.environment = env
        let pipe = Pipe()
        process.standardError = pipe
        process.standardOutput = FileHandle.nullDevice
        do {
            try process.run()
            running = true
            Task {
                let (ok, message) = await Task.detached {
                    let raw = pipe.fileHandleForReading.readDataToEndOfFile()
                    process.waitUntilExit()
                    return (process.terminationStatus == 0, String(decoding: raw.suffix(1500), as: UTF8.self))
                }.value
                running = false
                if ok { self.load(out.appendingPathComponent("report.json")) }
                else { self.error = "实验未完成，请确认解释器已安装 PyTorch。\n\n\(message)" }
            }
        } catch { self.error = error.localizedDescription }
    }
}
