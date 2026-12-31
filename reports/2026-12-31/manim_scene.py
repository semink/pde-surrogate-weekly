from manim import *
import numpy as np


class TransolverPhysicsAttention(Scene):
    """3Blue1Brown-style intuitive visualization of Transolver's Physics-Attention:
    Unstructured Mesh -> Slice (Physics-Aware Tokens) -> Attention -> Deslice.
    """

    def construct(self):
        self.camera.background_color = "#0D1117"
        FONT = "DejaVu Sans"

        # Color palette (physical zones around an airfoil)
        C_BG_CARD = "#161B22"
        C_BORDER = "#30363D"
        C_TEXT = "#F0F6FC"
        C_MUTED = "#8B949E"
        C_MESH = "#4B5563"

        SLICE_COLORS = [
            "#FF6B6B",  # z1: Leading Edge / Stagnation (High Pressure)
            "#38BDF8",  # z2: Upper Suction (High Velocity)
            "#FBBF24",  # z3: Lower Boundary / Shear Layer
            "#A78BFA",  # z4: Trailing Wake / Vorticity
        ]
        SLICE_NAMES = [
            ("z₁", "Stagnation (High P)"),
            ("z₂", "Suction (High V)"),
            ("z₃", "Boundary Layer"),
            ("z₄", "Trailing Wake"),
        ]

        # ------------------------------------------------------------------
        # Top Header Area (y in [2.6, 3.8])
        # ------------------------------------------------------------------
        title = Text(
            "Transolver: Physics-Attention",
            font=FONT,
            font_size=34,
            weight=BOLD,
            color=C_TEXT,
        ).to_edge(UP, buff=0.32)

        subtitle = Text(
            "Solving PDEs on arbitrary meshes in O(N·M) linear complexity",
            font=FONT,
            font_size=20,
            color=C_MUTED,
        ).next_to(title, DOWN, buff=0.14)

        divider = Line(
            LEFT * 6.5, RIGHT * 6.5, color=C_BORDER, stroke_width=1.5
        ).next_to(subtitle, DOWN, buff=0.18)

        def make_badge(msg, border_color=C_BORDER, text_color=C_TEXT):
            txt = Text(msg, font=FONT, font_size=19, color=text_color)
            box = RoundedRectangle(
                corner_radius=0.18,
                width=txt.width + 0.7,
                height=0.58,
                fill_color=C_BG_CARD,
                fill_opacity=0.95,
                stroke_color=border_color,
                stroke_width=1.6,
            )
            txt.move_to(box.get_center())
            return VGroup(box, txt).to_edge(DOWN, buff=0.32)

        def update_subtitle(new_text, accent="#38BDF8"):
            new_sub = Text(
                new_text, font=FONT, font_size=20, color=accent
            ).next_to(title, DOWN, buff=0.14)
            return Transform(subtitle, new_sub, run_time=0.55)

        self.play(
            FadeIn(title, shift=DOWN * 0.15),
            FadeIn(subtitle, shift=DOWN * 0.1),
            Create(divider),
            run_time=0.9,
        )

        # ------------------------------------------------------------------
        # Build Realistic Unstructured Airfoil Mesh (NACA 0015-like profile)
        # ------------------------------------------------------------------
        def airfoil_y(xc):
            # Half-thickness for NACA 0015
            t = 0.16
            return 5 * t * (
                0.2969 * np.sqrt(np.clip(xc, 0, 1))
                - 0.1260 * xc
                - 0.3516 * xc**2
                + 0.2843 * xc**3
                - 0.1015 * xc**4
            )

        # Airfoil center initially at ORIGIN, then shifts left
        chord = 2.8
        x0 = -1.4  # leading edge relative x

        upper_pts = []
        lower_pts = []
        xs_curve = np.linspace(0.0, 1.0, 40)
        for xc in xs_curve:
            px = x0 + xc * chord
            py = airfoil_y(xc) * chord + 0.18 * np.sin(np.pi * xc)  # slight camber
            upper_pts.append(np.array([px, py, 0.0]))
        for xc in reversed(xs_curve):
            px = x0 + xc * chord
            py = -airfoil_y(xc) * chord + 0.18 * np.sin(np.pi * xc)
            lower_pts.append(np.array([px, py, 0.0]))

        airfoil_poly = Polygon(
            *(upper_pts + lower_pts),
            color="#E2E8F0",
            fill_color="#1E293B",
            fill_opacity=0.9,
            stroke_width=2.5,
        )

        # Generate ~52 unstructured mesh points around airfoil with physical zone labels
        # Zone 0: Leading edge (stagnation), Zone 1: Upper suction,
        # Zone 2: Lower boundary, Zone 3: Trailing wake
        rng = np.random.default_rng(42)
        mesh_coords = []
        mesh_zones = []

        # Leading edge cluster (Zone 0)
        for ang in np.linspace(0.62 * np.pi, 1.38 * np.pi, 10):
            for r in [0.22, 0.56]:
                px = x0 + r * np.cos(ang) + rng.uniform(-0.04, 0.04)
                py = r * np.sin(ang) + rng.uniform(-0.04, 0.04)
                if len(mesh_coords) < 13:
                    mesh_coords.append(np.array([px, py, 0.0]))
                    mesh_zones.append(0)

        # Upper suction surface (Zone 1)
        for xc in np.linspace(0.12, 0.88, 7):
            base_y = airfoil_y(xc) * chord + 0.18 * np.sin(np.pi * xc)
            for dy in [0.24, 0.66]:
                px = x0 + xc * chord + rng.uniform(-0.06, 0.06)
                py = base_y + dy + rng.uniform(-0.05, 0.06)
                mesh_coords.append(np.array([px, py, 0.0]))
                mesh_zones.append(1)

        # Lower surface (Zone 2)
        for xc in np.linspace(0.12, 0.88, 6):
            base_y = -airfoil_y(xc) * chord + 0.18 * np.sin(np.pi * xc)
            for dy in [0.26, 0.68]:
                px = x0 + xc * chord + rng.uniform(-0.06, 0.06)
                py = base_y - dy + rng.uniform(-0.05, 0.05)
                mesh_coords.append(np.array([px, py, 0.0]))
                mesh_zones.append(2)

        # Trailing wake (Zone 3)
        for dx in np.linspace(0.15, 1.45, 5):
            for wy in [-0.42, 0.0, 0.42]:
                px = x0 + chord + dx + rng.uniform(-0.06, 0.06)
                py = wy + 0.14 * np.sin(2.5 * dx) + rng.uniform(-0.06, 0.06)
                mesh_coords.append(np.array([px, py, 0.0]))
                mesh_zones.append(3)

        # Mesh edges (local k-NN wireframe for authentic unstructured mesh look)
        mesh_edges = VGroup()
        pts_arr = np.array(mesh_coords)
        for i in range(len(pts_arr)):
            dists = np.linalg.norm(pts_arr - pts_arr[i], axis=1)
            nn_idx = np.argsort(dists)[1:4]
            for j in nn_idx:
                if i < j and dists[j] < 0.95:
                    mesh_edges.add(
                        Line(
                            pts_arr[i],
                            pts_arr[j],
                            color="#263042",
                            stroke_width=1.0,
                            stroke_opacity=0.65,
                        )
                    )

        mesh_dots = VGroup(
            *[
                Dot(pt, radius=0.065, color="#94A3B8")
                for pt in mesh_coords
            ]
        )

        mesh_label = Text(
            "Unstructured CFD Mesh (N points)",
            font=FONT,
            font_size=17,
            color=C_MUTED,
        ).next_to(mesh_dots, DOWN, buff=0.28)

        airfoil_group = VGroup(mesh_edges, airfoil_poly, mesh_dots, mesh_label)
        airfoil_group.move_to(ORIGIN + UP * 0.05)

        # ------------------------------------------------------------------
        # ACT 1: Why Standard Attention Fails on Large Meshes
        # ------------------------------------------------------------------
        badge = make_badge(
            "Problem: Standard Transformer connects every mesh point pair  →  O(N²) explodes!",
            border_color="#FF6B6B",
            text_color="#FCA5A5",
        )

        self.play(
            Create(mesh_edges, lag_ratio=0.01),
            DrawBorderThenFill(airfoil_poly),
            LaggedStart(*[GrowFromCenter(d) for d in mesh_dots], lag_ratio=0.015),
            FadeIn(mesh_label),
            run_time=1.3,
        )

        # Show dense O(N^2) all-to-all lines flashing on a subset
        o2_lines = VGroup()
        sample_idx = np.linspace(0, len(mesh_dots) - 1, 18, dtype=int)
        for idx_a in range(len(sample_idx)):
            for idx_b in range(idx_a + 1, len(sample_idx)):
                p1 = mesh_dots[sample_idx[idx_a]].get_center()
                p2 = mesh_dots[sample_idx[idx_b]].get_center()
                o2_lines.add(
                    Line(p1, p2, color="#EF4444", stroke_width=0.9, stroke_opacity=0.28)
                )

        self.play(
            Create(o2_lines, lag_ratio=0.004),
            FadeIn(badge, shift=UP * 0.15),
            run_time=1.5,
        )
        self.wait(1.0)

        # Clean up O(N^2) web and shift airfoil left
        self.play(
            FadeOut(o2_lines),
            airfoil_group.animate.scale(0.86).move_to(LEFT * 3.15 + UP * 0.05),
            FadeOut(badge),
            run_time=1.0,
        )

        # ------------------------------------------------------------------
        # ACT 2: Step 1 — Slice (Assign Mesh Points to M Physics-Aware Tokens)
        # ------------------------------------------------------------------
        badge1 = make_badge(
            "Slice: wᵢⱼ = Softmax(Proj(xᵢ))   →   zⱼ = Σ wᵢⱼ xᵢ / Σ wᵢⱼ   (M ≪ N)",
            border_color="#38BDF8",
            text_color=C_TEXT,
        )

        self.play(
            update_subtitle(
                "Step 1 · Slice — Softly group mesh points by shared physical state",
                accent="#38BDF8",
            ),
            FadeIn(badge1, shift=UP * 0.12),
            run_time=0.8,
        )

        # Color mesh points by physical zone
        color_anims = [
            mesh_dots[i].animate.set_color(SLICE_COLORS[mesh_zones[i]]).scale(1.18)
            for i in range(len(mesh_dots))
        ]
        self.play(LaggedStart(*color_anims, lag_ratio=0.015), run_time=1.4)

        # Build M=4 Physics Token Cards on the right
        token_cards = VGroup()
        token_y_positions = [1.45, 0.50, -0.45, -1.40]
        for j in range(4):
            col = SLICE_COLORS[j]
            sym, desc = SLICE_NAMES[j]
            card = RoundedRectangle(
                corner_radius=0.14,
                width=3.55,
                height=0.72,
                fill_color=C_BG_CARD,
                fill_opacity=0.95,
                stroke_color=col,
                stroke_width=2.2,
            )
            circle = Circle(
                radius=0.22,
                color=col,
                fill_color=col,
                fill_opacity=0.25,
                stroke_width=2.0,
            ).move_to(card.get_left() + RIGHT * 0.42)
            sym_txt = Text(
                sym, font=FONT, font_size=18, weight=BOLD, color=col
            ).move_to(circle.get_center())
            desc_txt = Text(
                desc, font=FONT, font_size=16, color=C_TEXT
            ).next_to(circle, RIGHT, buff=0.22)
            grp = VGroup(card, circle, sym_txt, desc_txt)
            grp.move_to(RIGHT * 3.35 + UP * token_y_positions[j])
            token_cards.add(grp)

        tokens_header = Text(
            "M Physics-Aware Tokens",
            font=FONT,
            font_size=17,
            weight=BOLD,
            color="#E2E8F0",
        ).next_to(token_cards, UP, buff=0.22)

        self.play(
            FadeIn(tokens_header),
            LaggedStart(
                *[FadeIn(c, shift=LEFT * 0.25) for c in token_cards],
                lag_ratio=0.12,
            ),
            run_time=1.0,
        )

        # Animate curved weighted flow lines from representative mesh points to their slice tokens
        flow_curves = VGroup()
        rep_indices_per_zone = {0: [1, 5, 9], 1: [14, 18, 22], 2: [28, 32, 35], 3: [40, 44, 49]}
        for z_id, idxs in rep_indices_per_zone.items():
            target_pt = token_cards[z_id][0].get_left()
            col = SLICE_COLORS[z_id]
            for idx in idxs:
                if idx < len(mesh_dots):
                    start_pt = mesh_dots[idx].get_center()
                    arc = CubicBezier(
                        start_pt,
                        start_pt + RIGHT * 1.4 + UP * (0.25 * (1.5 - z_id)),
                        target_pt + LEFT * 1.2,
                        target_pt,
                        color=col,
                        stroke_width=2.0,
                        stroke_opacity=0.75,
                    )
                    flow_curves.add(arc)

        self.play(
            LaggedStart(
                *[ShowPassingFlash(c.copy().set_stroke(width=4.0), time_width=0.5) for c in flow_curves],
                lag_ratio=0.05,
            ),
            LaggedStart(*[Create(c) for c in flow_curves], lag_ratio=0.04),
            run_time=1.8,
        )
        self.play(
            *[Indicate(c[1], color=SLICE_COLORS[i], scale_factor=1.22) for i, c in enumerate(token_cards)],
            run_time=0.8,
        )
        self.wait(0.7)

        # ------------------------------------------------------------------
        # ACT 3: Step 2 — Global Physics-Attention among M Tokens (O(M²))
        # ------------------------------------------------------------------
        badge2 = make_badge(
            "Physics-Attention: z' = Softmax(Q·Kᵀ / √C) V   →   Global coupling in O(M²)",
            border_color="#A78BFA",
            text_color=C_TEXT,
        )

        self.play(
            FadeOut(flow_curves),
            airfoil_group.animate.set_opacity(0.28),
            FadeOut(tokens_header),
            token_cards.animate.scale(0.86).move_to(RIGHT * 1.25 + UP * 0.02),
            update_subtitle(
                "Step 2 · Attention — Capture global physics interactions among M tokens",
                accent="#C084FC",
            ),
            Transform(badge1, badge2),
            run_time=1.1,
        )

        # Draw attention arcs between the 4 tokens on their right side + 4x4 heatmap matrix
        attn_weights = np.array([
            [0.45, 0.35, 0.12, 0.08],
            [0.30, 0.38, 0.10, 0.22],
            [0.14, 0.16, 0.42, 0.28],
            [0.12, 0.28, 0.22, 0.38],
        ])

        attn_arcs = VGroup()
        for i in range(4):
            for j in range(4):
                if i != j and attn_weights[i, j] >= 0.18:
                    p1 = token_cards[i][0].get_left() + LEFT * 0.05
                    p2 = token_cards[j][0].get_left() + LEFT * 0.05
                    rad = -0.55 if i < j else 0.55
                    arc = ArcBetweenPoints(
                        p1,
                        p2,
                        angle=rad,
                        color=SLICE_COLORS[i],
                        stroke_width=1.5 + 6.0 * attn_weights[i, j],
                        stroke_opacity=0.8,
                    )
                    attn_arcs.add(arc)

        # Build compact 4x4 Attention Matrix on the far right (x ≈ +4.75)
        cell_size = 0.56
        matrix_grid = VGroup()
        for r in range(4):
            for c in range(4):
                val = attn_weights[r, c]
                sq = Square(
                    side_length=cell_size - 0.06,
                    fill_color="#8B5CF6",
                    fill_opacity=float(np.clip(val * 1.9, 0.15, 0.95)),
                    stroke_color="#C4B5FD",
                    stroke_width=1.0,
                )
                sq.move_to(np.array([c * cell_size, -r * cell_size, 0.0]))
                vtxt = Text(
                    f"{val:.2f}",
                    font=FONT,
                    font_size=12,
                    color=C_TEXT if val > 0.25 else C_MUTED,
                ).move_to(sq.get_center())
                matrix_grid.add(VGroup(sq, vtxt))

        # Row and column labels
        row_labels = VGroup()
        col_labels = VGroup()
        for k in range(4):
            rl = Text(
                SLICE_NAMES[k][0], font=FONT, font_size=15, weight=BOLD, color=SLICE_COLORS[k]
            ).move_to(np.array([-0.52, -k * cell_size, 0.0]))
            cl = Text(
                SLICE_NAMES[k][0], font=FONT, font_size=15, weight=BOLD, color=SLICE_COLORS[k]
            ).move_to(np.array([k * cell_size, 0.48, 0.0]))
            row_labels.add(rl)
            col_labels.add(cl)

        mat_title = Text(
            "M × M Attention Map",
            font=FONT,
            font_size=16,
            weight=BOLD,
            color="#E2E8F0",
        ).move_to(np.array([1.5 * cell_size, 0.92, 0.0]))

        matrix_group = VGroup(matrix_grid, row_labels, col_labels, mat_title)
        matrix_group.move_to(RIGHT * 4.75 + UP * 0.08)

        self.play(
            LaggedStart(*[Create(a) for a in attn_arcs], lag_ratio=0.08),
            FadeIn(matrix_group, shift=LEFT * 0.2),
            run_time=1.5,
        )

        # Update token labels z_j -> z'_j with glowing highlight
        updated_syms = []
        for j in range(4):
            old_sym = token_cards[j][2]
            new_sym = Text(
                f"z'{chr(0x2081 + j)}",
                font=FONT,
                font_size=16,
                weight=BOLD,
                color="#FFFFFF",
            ).move_to(old_sym.get_center())
            updated_syms.append(Transform(old_sym, new_sym))

        self.play(
            *updated_syms,
            *[
                token_cards[j][0].animate.set_stroke(color="#FDE047", width=2.8)
                for j in range(4)
            ],
            run_time=1.0,
        )
        self.wait(1.0)

        # ------------------------------------------------------------------
        # ACT 4: Step 3 — Deslice (Broadcast Updated States Back to Mesh)
        # ------------------------------------------------------------------
        badge3 = make_badge(
            "Deslice: x'ᵢ = Σ wᵢⱼ z'ⱼ   →   Updated physical field reconstructed on every mesh node",
            border_color="#34D399",
            text_color=C_TEXT,
        )

        self.play(
            FadeOut(attn_arcs),
            FadeOut(matrix_group),
            airfoil_group.animate.set_opacity(1.0),
            token_cards.animate.scale(1 / 0.86).move_to(RIGHT * 3.35 + UP * 0.02),
            update_subtitle(
                "Step 3 · Deslice — Project updated physics states back to original mesh",
                accent="#34D399",
            ),
            Transform(badge1, badge3),
            run_time=1.1,
        )

        # Reverse flow pulses from z'_j back to mesh points
        rev_curves = VGroup()
        for z_id, idxs in rep_indices_per_zone.items():
            start_pt = token_cards[z_id][0].get_left()
            col = SLICE_COLORS[z_id]
            for idx in idxs:
                if idx < len(mesh_dots):
                    end_pt = mesh_dots[idx].get_center()
                    arc = CubicBezier(
                        start_pt,
                        start_pt + LEFT * 1.2,
                        end_pt + RIGHT * 1.4 + UP * (0.25 * (1.5 - z_id)),
                        end_pt,
                        color="#34D399",
                        stroke_width=2.2,
                        stroke_opacity=0.8,
                    )
                    rev_curves.add(arc)

        self.play(
            LaggedStart(
                *[ShowPassingFlash(c.copy().set_stroke(color="#FDE047", width=4.5), time_width=0.55) for c in rev_curves],
                lag_ratio=0.05,
            ),
            LaggedStart(*[Create(c) for c in rev_curves], lag_ratio=0.04),
            run_time=1.7,
        )

        # Highlight updated mesh field with soft glowing rings
        glow_rings = VGroup()
        for i in range(0, len(mesh_dots), 2):
            col = SLICE_COLORS[mesh_zones[i]]
            glow_rings.add(
                Circle(
                    radius=0.14,
                    color=col,
                    stroke_width=1.8,
                    stroke_opacity=0.55,
                ).move_to(mesh_dots[i].get_center())
            )

        self.play(
            LaggedStart(*[FadeIn(r, scale=0.5) for r in glow_rings], lag_ratio=0.02),
            FadeOut(rev_curves),
            run_time=1.2,
        )
        self.wait(0.8)

        # ------------------------------------------------------------------
        # ACT 5: Takeaway — Complexity & Continuous Integral Operator View
        # ------------------------------------------------------------------
        self.play(
            FadeOut(airfoil_group),
            FadeOut(glow_rings),
            FadeOut(token_cards),
            FadeOut(badge1),
            update_subtitle(
                "Why Transolver Works: Physics-Attention = Learnable Integral Operator",
                accent="#FBBF24",
            ),
            run_time=0.9,
        )

        # Two crisp comparison cards side-by-side
        left_card = RoundedRectangle(
            corner_radius=0.18,
            width=5.7,
            height=2.85,
            fill_color=C_BG_CARD,
            fill_opacity=0.96,
            stroke_color="#EF4444",
            stroke_width=2.0,
        ).move_to(LEFT * 3.15 + UP * 0.25)

        l_hdr = Text(
            "Standard Attention", font=FONT, font_size=22, weight=BOLD, color="#FCA5A5"
        ).move_to(left_card.get_top() + DOWN * 0.52)
        l_eq = Text(
            "O( N² · C )", font=FONT, font_size=30, weight=BOLD, color="#FF6B6B"
        ).move_to(left_card.get_center() + UP * 0.05)
        l_desc = Text(
            "Attends over raw mesh points.\nFails at N = 100k–1M industrial meshes.",
            font=FONT,
            font_size=16,
            color=C_MUTED,
            line_spacing=1.25,
        ).move_to(left_card.get_bottom() + UP * 0.65)

        right_card = RoundedRectangle(
            corner_radius=0.18,
            width=5.7,
            height=2.85,
            fill_color=C_BG_CARD,
            fill_opacity=0.96,
            stroke_color="#34D399",
            stroke_width=2.2,
        ).move_to(RIGHT * 3.15 + UP * 0.25)

        r_hdr = Text(
            "Transolver Physics-Attention", font=FONT, font_size=22, weight=BOLD, color="#6EE7B7"
        ).move_to(right_card.get_top() + DOWN * 0.52)
        r_eq = Text(
            "O( N·M·C + M²·C ) ≈ O(N)", font=FONT, font_size=26, weight=BOLD, color="#34D399"
        ).move_to(right_card.get_center() + UP * 0.05)
        r_desc = Text(
            "Slices N points into M≈64 physical states.\nGeometry-general & +22% SOTA accuracy.",
            font=FONT,
            font_size=16,
            color=C_MUTED,
            line_spacing=1.25,
        ).move_to(right_card.get_bottom() + UP * 0.65)

        final_badge = make_badge(
            "Operator Equivalence:  G(u)(g) = ∫ κ(g, ξ) u(ξ) dξ   ≈   Deslice · Attn(M) · Slice",
            border_color="#FBBF24",
            text_color="#FDE68A",
        )

        self.play(
            FadeIn(VGroup(left_card, l_hdr, l_eq, l_desc), shift=UP * 0.2),
            FadeIn(VGroup(right_card, r_hdr, r_eq, r_desc), shift=UP * 0.2),
            FadeIn(final_badge, shift=UP * 0.15),
            run_time=1.1,
        )
        self.wait(2.8)
