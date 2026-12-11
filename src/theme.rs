//! Light theme with a white background, and a soft graphite dark theme.

use eframe::egui::{self, Color32, CornerRadius, Stroke, Theme, Visuals};

pub const ACCENT_LIGHT: Color32 = Color32::from_rgb(0x4F, 0x46, 0xE5); // indigo
pub const ACCENT_DARK: Color32 = Color32::from_rgb(0x8B, 0x7C, 0xF6); // violet

pub struct Palette {
    pub bg: Color32,
    pub panel: Color32,
    pub card: Color32,
    pub border: Color32,
    pub text: Color32,
    pub muted: Color32,
    pub accent: Color32,
    pub accent_text: Color32,
    pub ok: Color32,
    pub warn: Color32,
    pub bad: Color32,
}

pub fn palette(dark: bool) -> Palette {
    if dark {
        Palette {
            bg: Color32::from_rgb(0x0F, 0x11, 0x15),
            panel: Color32::from_rgb(0x15, 0x18, 0x1E),
            card: Color32::from_rgb(0x1C, 0x20, 0x28),
            border: Color32::from_rgb(0x2A, 0x2F, 0x3A),
            text: Color32::from_rgb(0xE7, 0xE9, 0xEE),
            muted: Color32::from_rgb(0x9A, 0xA1, 0xAF),
            accent: ACCENT_DARK,
            accent_text: Color32::from_rgb(0x10, 0x0C, 0x24),
            ok: Color32::from_rgb(0x4A, 0xDE, 0x80),
            warn: Color32::from_rgb(0xFB, 0xBF, 0x24),
            bad: Color32::from_rgb(0xF8, 0x71, 0x71),
        }
    } else {
        Palette {
            bg: Color32::WHITE,
            panel: Color32::WHITE,
            card: Color32::from_rgb(0xF7, 0xF7, 0xF9),
            border: Color32::from_rgb(0xE4, 0xE4, 0xE7),
            text: Color32::from_rgb(0x18, 0x18, 0x1B),
            muted: Color32::from_rgb(0x71, 0x71, 0x7A),
            accent: ACCENT_LIGHT,
            accent_text: Color32::WHITE,
            ok: Color32::from_rgb(0x16, 0xA3, 0x4A),
            warn: Color32::from_rgb(0xD9, 0x77, 0x06),
            bad: Color32::from_rgb(0xDC, 0x26, 0x26),
        }
    }
}

fn visuals(dark: bool) -> Visuals {
    let p = palette(dark);
    let mut v = if dark {
        Visuals::dark()
    } else {
        Visuals::light()
    };
    let r = CornerRadius::same(8);
    v.panel_fill = p.bg;
    v.window_fill = p.panel;
    v.window_stroke = Stroke::new(1.0, p.border);
    v.window_corner_radius = CornerRadius::same(12);
    v.menu_corner_radius = CornerRadius::same(10);
    v.extreme_bg_color = if dark {
        Color32::from_rgb(0x12, 0x14, 0x19)
    } else {
        Color32::WHITE
    };
    v.text_edit_bg_color = Some(if dark {
        Color32::from_rgb(0x12, 0x14, 0x19)
    } else {
        Color32::WHITE
    });
    v.faint_bg_color = p.card;
    v.hyperlink_color = p.accent;
    v.selection.bg_fill = p.accent.gamma_multiply(if dark { 0.55 } else { 0.25 });
    v.selection.stroke = Stroke::new(1.0, p.accent);
    v.override_text_color = None;
    v.warn_fg_color = p.warn;
    v.error_fg_color = p.bad;

    let w = &mut v.widgets;
    w.noninteractive.bg_fill = p.panel;
    w.noninteractive.weak_bg_fill = p.panel;
    w.noninteractive.bg_stroke = Stroke::new(1.0, p.border);
    w.noninteractive.fg_stroke = Stroke::new(1.0, p.text);
    w.noninteractive.corner_radius = r;

    w.inactive.bg_fill = p.card;
    w.inactive.weak_bg_fill = p.card;
    w.inactive.bg_stroke = Stroke::new(1.0, p.border);
    w.inactive.fg_stroke = Stroke::new(1.0, p.text);
    w.inactive.corner_radius = r;

    let hover = if dark {
        Color32::from_rgb(0x25, 0x2A, 0x35)
    } else {
        Color32::from_rgb(0xEE, 0xEE, 0xF2)
    };
    w.hovered.bg_fill = hover;
    w.hovered.weak_bg_fill = hover;
    w.hovered.bg_stroke = Stroke::new(1.0, p.accent.gamma_multiply(0.6));
    w.hovered.fg_stroke = Stroke::new(1.5, p.text);
    w.hovered.corner_radius = r;
    w.hovered.expansion = 0.0;

    w.active.bg_fill = p.accent.gamma_multiply(0.3);
    w.active.weak_bg_fill = p.accent.gamma_multiply(0.3);
    w.active.bg_stroke = Stroke::new(1.0, p.accent);
    w.active.fg_stroke = Stroke::new(1.5, p.text);
    w.active.corner_radius = r;
    w.active.expansion = 0.0;

    w.open.bg_fill = p.card;
    w.open.weak_bg_fill = p.card;
    w.open.bg_stroke = Stroke::new(1.0, p.accent);
    w.open.corner_radius = r;
    v
}

pub fn install(ctx: &egui::Context) {
    ctx.set_visuals_of(Theme::Light, visuals(false));
    ctx.set_visuals_of(Theme::Dark, visuals(true));
    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
        style.spacing.button_padding = egui::vec2(12.0, 6.0);
        style.spacing.interact_size.y = 30.0;
        style.spacing.combo_width = 200.0;
        use egui::{FontFamily, FontId, TextStyle};
        style.text_styles = [
            (
                TextStyle::Heading,
                FontId::new(20.0, FontFamily::Proportional),
            ),
            (TextStyle::Body, FontId::new(14.0, FontFamily::Proportional)),
            (
                TextStyle::Monospace,
                FontId::new(12.5, FontFamily::Monospace),
            ),
            (
                TextStyle::Button,
                FontId::new(14.0, FontFamily::Proportional),
            ),
            (
                TextStyle::Small,
                FontId::new(11.5, FontFamily::Proportional),
            ),
        ]
        .into();
    });
}

pub fn apply_choice(ctx: &egui::Context, choice: crate::settings::ThemeChoice) {
    use crate::settings::ThemeChoice::*;
    ctx.set_theme(match choice {
        System => egui::ThemePreference::System,
        Light => egui::ThemePreference::Light,
        Dark => egui::ThemePreference::Dark,
    });
}
