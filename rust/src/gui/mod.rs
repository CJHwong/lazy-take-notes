//! The native window (GPUI Kit): the front end of the macOS .app. Each screen
//! is a view over the same runtime the TUI drives, so this module holds no
//! session logic of its own.

mod bridge;
mod builder;
mod design;
mod dialogs;
#[cfg(target_os = "macos")]
mod dock_icon;
mod env;
pub(crate) mod icons;
mod keyscroll;
mod preflight;
mod session;
mod settings;
mod shell;
mod template_picker;
mod theme;
mod view;
mod widgets;
#[cfg(target_os = "macos")]
mod window_move;

use std::sync::OnceLock;

use gpui_kit::*;

use crate::gui::shell::Shell;

actions!(
    ltn,
    [
        Quit,
        CloseWindow,
        NewSession,
        OpenSettings,
        ShowHelp,
        TogglePause,
        StopSession,
        FinishSession,
        DigestNow,
        ToggleMute,
        QuickAction1,
        QuickAction2,
        QuickAction3,
        QuickAction4,
        QuickAction5,
        CopyTranscript,
        CopyDigest,
        RenameSession,
        ShowInFinder,
        ScrollPageUp,
        ScrollPageDown,
        ScrollTop,
        ScrollBottom,
        HideApp,
        HideOthers,
        ShowAll,
        Minimize,
        Zoom
    ]
);

/// Run `act` on the window that has the keys, once the key dispatch ends.
fn on_active_window(cx: &mut App, act: fn(&Window)) {
    cx.defer(move |cx| {
        if let Some(handle) = cx.active_window() {
            let _ = handle.update(cx, |_, window, _| act(window));
        }
    });
}

/// The platform's command key: Cmd on macOS, Ctrl elsewhere. `KeyBinding::new`
/// parses without an OS, so `secondary-` would panic and cannot be used.
macro_rules! key {
    ($k:literal) => {
        if cfg!(target_os = "macos") {
            concat!("cmd-", $k)
        } else {
            concat!("ctrl-", $k)
        }
    };
    ($prefix:literal, $k:literal) => {
        if cfg!(target_os = "macos") {
            concat!($prefix, "cmd-", $k)
        } else {
            concat!($prefix, "ctrl-", $k)
        }
    };
}

/// The window's own keys.
fn window_bindings() -> Vec<KeyBinding> {
    vec![
        KeyBinding::new(key!("q"), Quit, None),
        KeyBinding::new(key!("w"), CloseWindow, None),
        KeyBinding::new(key!("n"), NewSession, None),
        KeyBinding::new(key!(","), OpenSettings, None),
        KeyBinding::new(key!("h"), HideApp, None),
        KeyBinding::new(key!("alt-", "h"), HideOthers, None),
        KeyBinding::new(key!("m"), Minimize, None),
    ]
}

/// The keys of the live session pane: its commands work only there.
fn session_bindings() -> Vec<KeyBinding> {
    let session = Some(SESSION_CONTEXT);
    vec![
        KeyBinding::new(key!("."), StopSession, session),
        KeyBinding::new(key!("enter"), FinishSession, session),
        KeyBinding::new(key!("d"), DigestNow, session),
        KeyBinding::new(key!("shift-", "m"), ToggleMute, session),
        KeyBinding::new(key!("1"), QuickAction1, session),
        KeyBinding::new(key!("2"), QuickAction2, session),
        KeyBinding::new(key!("3"), QuickAction3, session),
        KeyBinding::new(key!("4"), QuickAction4, session),
        KeyBinding::new(key!("5"), QuickAction5, session),
        KeyBinding::new(key!("shift-", "c"), CopyTranscript, session),
        KeyBinding::new(key!("alt-", "c"), CopyDigest, session),
        KeyBinding::new(key!("l"), RenameSession, session),
        KeyBinding::new(key!("shift-", "r"), ShowInFinder, session),
        // A text field binds these keys too, and its binding wins while it has
        // the focus.
        KeyBinding::new("pageup", ScrollPageUp, session),
        KeyBinding::new("pagedown", ScrollPageDown, session),
        KeyBinding::new("home", ScrollTop, session),
        KeyBinding::new("end", ScrollBottom, session),
    ]
}

/// The standard text commands. A text field handles them; elsewhere the
/// items are off.
fn edit_menu() -> Menu {
    use gpui_kit::component::input;
    Menu::new("Edit").items([
        MenuItem::os_action("Undo", input::Undo, OsAction::Undo),
        MenuItem::os_action("Redo", input::Redo, OsAction::Redo),
        MenuItem::separator(),
        MenuItem::os_action("Cut", input::Cut, OsAction::Cut),
        MenuItem::os_action("Copy", input::Copy, OsAction::Copy),
        MenuItem::os_action("Paste", input::Paste, OsAction::Paste),
        MenuItem::os_action("Select All", input::SelectAll, OsAction::SelectAll),
    ])
}

/// The key context of the live session pane: its commands work only there.
pub(crate) const SESSION_CONTEXT: &str = "Session";

/// The quick action at `index` (from 0), as a menu or key command.
pub(crate) fn quick_action(index: usize) -> Option<Box<dyn Action>> {
    let action: Box<dyn Action> = match index {
        0 => Box::new(QuickAction1),
        1 => Box::new(QuickAction2),
        2 => Box::new(QuickAction3),
        3 => Box::new(QuickAction4),
        4 => Box::new(QuickAction5),
        _ => return None,
    };
    Some(action)
}

fn session_menu() -> Menu {
    Menu::new("Session").items([
        MenuItem::action("Pause or Resume Recording", TogglePause),
        MenuItem::action("Stop", StopSession),
        MenuItem::action("Finish Session", FinishSession),
        MenuItem::separator(),
        MenuItem::action("Update Notes", DigestNow),
        MenuItem::action("Mute Microphone", ToggleMute),
        MenuItem::action("Ask AI 1", QuickAction1),
        MenuItem::action("Ask AI 2", QuickAction2),
        MenuItem::action("Ask AI 3", QuickAction3),
        MenuItem::action("Ask AI 4", QuickAction4),
        MenuItem::action("Ask AI 5", QuickAction5),
        MenuItem::separator(),
        MenuItem::action("Copy Transcript", CopyTranscript),
        MenuItem::action("Copy Notes", CopyDigest),
        MenuItem::separator(),
        MenuItem::action("Rename…", RenameSession),
        MenuItem::action(design::SHOW_FOLDER, ShowInFinder),
    ])
}

/// Where sessions go when LTN_OUTPUT_DIR does not say.
const DEFAULT_OUTPUT_DIR: &str = "~/Documents/LazyTakeNotes";

static RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();

/// The tokio runtime every background task of the window runs on.
pub(crate) fn runtime() -> tokio::runtime::Handle {
    RUNTIME
        .get_or_init(|| {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .thread_name("ltn-gui-worker")
                .build()
                .expect("the tokio runtime starts")
        })
        .handle()
        .clone()
}

/// Open the window and run until it closes. Returns the exit code.
pub fn run() -> i32 {
    env::import_login_environment();
    // A Finder start runs in `/`, so the default `./output` cannot work, and
    // the kiosk flag lets the system audio helper ask for its permission.
    // SAFETY: no other thread runs yet.
    unsafe {
        if std::env::var_os("LTN_OUTPUT_DIR").is_none() {
            std::env::set_var("LTN_OUTPUT_DIR", DEFAULT_OUTPUT_DIR);
        }
        std::env::set_var("LTN_KIOSK", "1");
    }
    let _ = runtime();
    application()
        .with_assets(icons::AppAssets)
        .run(|cx: &mut App| {
            init(cx);
            #[cfg(target_os = "macos")]
            dock_icon::set_outside_bundle();
            cx.bind_keys(window_bindings());
            cx.bind_keys(session_bindings());
            // A key reaches these while the window dispatches it, and the
            // window cannot be updated then: each runs once the dispatch ends.
            cx.on_action(|_: &Quit, cx: &mut App| cx.defer(shell::request_quit));
            cx.on_action(|_: &CloseWindow, cx: &mut App| cx.defer(shell::request_quit));
            cx.on_action(|_: &NewSession, cx: &mut App| cx.defer(shell::new_session));
            cx.on_action(|_: &OpenSettings, cx: &mut App| cx.defer(shell::open_settings));
            // The live session pane shows its own help; this one serves the rest.
            cx.on_action(|_: &ShowHelp, cx: &mut App| cx.defer(shell::show_help));
            cx.on_action(|_: &HideApp, cx: &mut App| cx.hide());
            cx.on_action(|_: &HideOthers, cx: &mut App| cx.hide_other_apps());
            cx.on_action(|_: &ShowAll, cx: &mut App| cx.unhide_other_apps());
            cx.on_action(|_: &Minimize, cx: &mut App| {
                on_active_window(cx, Window::minimize_window)
            });
            cx.on_action(|_: &Zoom, cx: &mut App| on_active_window(cx, Window::zoom_window));
            cx.set_menus([
                Menu::new("Lazy Take Notes").items([
                    MenuItem::action("Settings…", OpenSettings),
                    MenuItem::separator(),
                    MenuItem::os_submenu("Services", SystemMenuType::Services),
                    MenuItem::separator(),
                    MenuItem::action("Hide Lazy Take Notes", HideApp),
                    MenuItem::action("Hide Others", HideOthers),
                    MenuItem::action("Show All", ShowAll),
                    MenuItem::separator(),
                    MenuItem::action("Quit Lazy Take Notes", Quit),
                ]),
                Menu::new("File").items([
                    MenuItem::action("New Session", NewSession),
                    MenuItem::separator(),
                    MenuItem::action("Close Window", CloseWindow),
                ]),
                edit_menu(),
                session_menu(),
                // AppKit adds full screen, tiling and the window list to the menu
                // named Window.
                Menu::new("Window").items([
                    MenuItem::action("Minimize", Minimize),
                    MenuItem::action("Zoom", Zoom),
                ]),
                Menu::new("Help").items([MenuItem::action("Lazy Take Notes Help", ShowHelp)]),
            ]);
            // macOS keeps the traffic lights inset in the app's title row. The
            // other platforms take the native title bar, so the window can be
            // moved and closed before the app draws anything.
            #[cfg(target_os = "macos")]
            let titlebar = TitlebarOptions {
                title: Some("Lazy Take Notes".into()),
                appears_transparent: true,
                traffic_light_position: Some(shell::TRAFFIC_LIGHTS),
            };
            #[cfg(not(target_os = "macos"))]
            let titlebar = TitlebarOptions {
                title: Some("Lazy Take Notes".into()),
                ..Default::default()
            };
            let options = WindowOptions {
                titlebar: Some(titlebar),
                // The panes move the window themselves under the macOS title row.
                app_owns_titlebar_drag: cfg!(target_os = "macos"),
                window_bounds: Some(WindowBounds::centered(
                    None,
                    size(design::size::WINDOW_W, design::size::WINDOW_H),
                    cx,
                )),
                window_min_size: Some(size(design::size::WINDOW_MIN_W, design::size::WINDOW_MIN_H)),
                ..Default::default()
            };
            let opened = open_window(options, cx, |window, cx| {
                cx.new(|cx| Shell::new(window, cx))
            });
            match opened {
                Ok((handle, shell)) => shell::watch_close(handle, shell, cx),
                Err(e) => {
                    eprintln!("Could not open the window: {e}");
                    cx.quit();
                }
            }
        });
    crate::app::logging::close_file_logging();
    0
}

#[cfg(test)]
mod tests {
    /// `KeyBinding::new` parses its string and panics on one it cannot read,
    /// so building both lists proves every binding. A `secondary-` string
    /// would panic here: the constructor parses with no OS. This module does
    /// not glob-import the parent: the kit exports a `test` macro, and the
    /// glob would make `#[test]` expand that instead of the builtin.
    #[test]
    fn every_binding_parses() {
        assert!(!super::window_bindings().is_empty());
        assert!(!super::session_bindings().is_empty());
    }
}
