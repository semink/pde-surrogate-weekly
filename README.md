# PDE Surrogate Weekly Digest

매주 월요일 오전 8시(스위스 시간, `Europe/Zurich`)에 **PDE Surrogate** 최신 논문(특히 **Transolver 기반 아키텍처** 및 **Neural Operator** 중심)을 직관적인 해설, **Manim (3b1b 스타일) 애니메이션**, 그리고 **인터랙티브 HTML 리포트**와 함께 정리하는 아카이브입니다.

## Repository Structure

```text
pde-surrogate-weekly/
├── README.md                     # 전체 리포트 아카이브 인덱스
└── reports/
    └── YYYY-MM-DD/
        ├── README.md             # 주간 논문 요약 (3~5편) + 대표 논문 1편 심층 직관 해설
        ├── index.html            # 인터랙티브 HTML 리포트 (애니메이션 포함)
        ├── manim_scene.py        # 대표 논문 핵심 직관 시각화 Manim 스크립트
        ├── animation.gif         # 렌더링된 Manim 애니메이션 (README/웹 미리보기용)
        └── animation.mp4         # 렌더링된 Manim 고화질 영상
```

## Weekly Archive

<!-- ARCHIVE_TABLE_START -->
| Date | Spotlight Paper | Highlights | Report | Visual |
| :--- | :--- | :--- | :---: | :---: |
| **2026-12-31** *(Issue #0)* | **Transolver** *(ICML 2024)* | Foundations Special: DeepONet → FNO → GINO → Transolver → Transolver++ (+ Poseidon) | [Web (Live)](https://semink.github.io/pde-surrogate-weekly/reports/2026-12-31/) · [README](./reports/2026-12-31/README.md) | [GIF](./reports/2026-12-31/animation.gif) · [MP4](./reports/2026-12-31/animation.mp4) |
<!-- ARCHIVE_TABLE_END -->

## Topics Tracked
- **Transolver & Physics-Attention Variants**: Slice/Deslice attention, geometric tokens, unstructured mesh transformers, scaling laws for physics foundation models
- **Neural Operators**: FNO, GINO, CNO, DeepONet, U-NO, Graph Neural Operators, Clifford/Spectral/Wavelet operators
- **PDE Surrogate Modeling**: Generalization across geometries/boundary conditions, multi-physics coupling, long-horizon rollout stability, physics-informed surrogates
