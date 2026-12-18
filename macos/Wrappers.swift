import SwiftUI

// The macOS 27 SDK declares State/StateObject as external macros whose plugin
// is not shipped with the Command Line Tools. Typealiases resolve to the
// original property wrappers in SwiftUICore (macros cannot appear in type
// position), which lets plain swiftc build SwiftUI views.
typealias StateW<Value> = SwiftUICore.State<Value>
typealias StateObjectW<T: ObservableObject> = SwiftUICore.StateObject<T>
