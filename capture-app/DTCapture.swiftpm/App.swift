// DTCapture 0.1 UI: preview, 5 s countdown, record, auto-stop, share the folder. UNTESTED (see Recorder.swift).
// Protocol: docs/capture_and_tape_protocol.md (A-pose, barefoot, turn slowly ~30 deg past the start).

import ARKit
import SwiftUI

@main
struct DTCaptureApp: App {
    var body: some Scene { WindowGroup { ContentView() } }
}

struct ContentView: View {
    @StateObject private var rec = Recorder()
    @State private var countdown = 0
    @State private var sharing = false
    private let maxSeconds = 75.0

    var body: some View {
        ZStack(alignment: .bottom) {
            PreviewView(session: rec.session).ignoresSafeArea()
            VStack(spacing: 12) {
                if countdown > 0 {
                    Text("\(countdown)").font(.system(size: 96, weight: .bold)).foregroundColor(.white)
                }
                Text(rec.recording ? "Recording: \(rec.framesWritten) frames, \(rec.framesDropped) dropped\n"
                                     + "Turn slowly in place, about 30° past the start, then stop."
                                   : rec.status)
                    .multilineTextAlignment(.center).padding(10)
                    .background(.black.opacity(0.6)).foregroundColor(.white).cornerRadius(10)
                HStack(spacing: 20) {
                    Button(rec.recording ? "Stop" : "Start (5 s countdown)") {
                        rec.recording ? rec.stop() : startCountdown()
                    }
                    .buttonStyle(.borderedProminent).disabled(countdown > 0)
                    if rec.lastFolder != nil && !rec.recording {
                        Button("Share recording") { sharing = true }.buttonStyle(.bordered)
                    }
                }
            }
            .padding(.bottom, 40)
        }
        .onAppear { rec.startPreview() }
        .sheet(isPresented: $sharing) {
            if let url = rec.lastFolder { ShareSheet(items: [url]) }
        }
    }

    private func startCountdown() {
        countdown = 5
        Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { t in
            countdown -= 1
            if countdown == 0 {
                t.invalidate()
                rec.start()
                DispatchQueue.main.asyncAfter(deadline: .now() + maxSeconds) { if rec.recording { rec.stop() } }
            }
        }
    }
}

struct PreviewView: UIViewRepresentable {
    let session: ARSession
    func makeUIView(context: Context) -> ARSCNView {
        let v = ARSCNView()
        v.session = session
        v.automaticallyUpdatesLighting = false
        return v
    }
    func updateUIView(_ uiView: ARSCNView, context: Context) {}
}

struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }
    func updateUIViewController(_ vc: UIActivityViewController, context: Context) {}
}
