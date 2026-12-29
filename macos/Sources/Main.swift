import SwiftUI

@main
struct PrecisionScopeApp: App {
    @StateObject private var state = Store()
    var body: some Scene {
        Window("PrecisionScope", id: "report") {
            Viewer(state: state)
                .onAppear { if state.report == nil { state.load(state.bundled) } }
                .onOpenURL { state.load($0) }
        }
        .defaultSize(width: 1120, height: 780)
        .windowResizability(.contentMinSize)
        .commands { CommandGroup(replacing: .newItem) {} }
    }
}
