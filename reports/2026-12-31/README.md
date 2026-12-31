# PDE Surrogate Weekly — Issue #0 (Foundations Special)

> **Date:** 2026-12-31 (Pilot / Milestone Edition)  
> **Focus:** PDE Surrogate Modeling의 5대 이정표 — **DeepONet → FNO → GINO → Transolver (Spotlight) → Transolver++**  
> **Interactive Report:** [`index.html`](./index.html) | **Manim Script:** [`manim_scene.py`](./manim_scene.py) | **Video:** [`animation.mp4`](./animation.mp4)

---

## 1. 한눈에 보는 PDE Surrogate 진화 지도 (5대 핵심 논문)

전통적인 수치해석(FEM, FVM, CFD)은 복잡한 3D 자동차나 항공기 주변의 유동을 풀 때 수 시간에서 수 주가 걸립니다. **Neural Operator & PDE Surrogate** 분야는 이 편미분방정식(PDE) 해법 자체를 신경망 연산자 $\mathcal{G}: \mathcal{A} \to \mathcal{U}$로 학습하여 **수 밀리초 만에 추론**하는 것을 목표로 진화해 왔습니다.

| # | 논문 (연도 / 학회) | arXiv | 핵심 한 줄 직관 | 해결한 병목 | 주요 적용 메시 |
| :-: | :--- | :---: | :--- | :--- | :--- |
| 1 | **DeepONet** (Lu et al., Nature MI 2021) | [1910.03193](https://arxiv.org/abs/1910.03193) | 입력 함수를 읽는 **Branch Net**과 좌표를 읽는 **Trunk Net**의 내적으로 임의 비선형 연산자를 근사 | 유한 벡터 매핑을 넘어 **함수 → 함수** 매핑의 보편 근사 정리 최초 구현 | 임의 쿼리 좌표 (Mesh-free) |
| 2 | **FNO** (Li et al., ICLR 2021) | [2010.08895](https://arxiv.org/abs/2010.08895) | 전역 적분 커널을 **FFT 주파수 공간의 곱셈**으로 치환해 저주파 전역 물리를 초고속 학습 | **해상도 불변(Zero-shot super-resolution)** 및 $O(N \log N)$ 전역 상호작용 | 정규 격자 (Uniform Grid) |
| 3 | **GINO** (Li et al., NeurIPS 2023) | [2309.00583](https://arxiv.org/abs/2309.00583) | **Signed Distance Function + GNO**로 불규칙 3D 메시를 잠재 정규 격자에 투영한 뒤 **FNO**로 계산 | FNO의 최대 약점인 **복잡한 3D 비정형 형상** 한계 돌파 | 대형 3D 비정형 메시 (자동차 등) |
| 4 | **Transolver ⭐** (Wu et al., ICML 2024) | [2402.02366](https://arxiv.org/abs/2402.02366) | 수만 개 메시 점을 **물리 상태별 $M$개 Slice 토큰**으로 묶어 Attention 수행 (**Physics-Attention**) | 표준 Transformer의 $O(N^2)$ 폭발과 FNO의 주기 경계 가정을 동시에 극복 | 일반 2D/3D 비정형 메시 (~수십만 점) |
| 5 | **Transolver++** (Luo, Wu et al., ICML 2025) | [2502.02414](https://arxiv.org/abs/2502.02414) | **Eidetic States(Ada-Temp + Gumbel-Softmax)**와 **초경량 병렬화**로 100만~250만 메시 점 정밀 해석 | 대규모 메시에서의 슬라이스 균일화 붕괴 및 멀티 GPU 메모리·통신 병목 해결 | 초고해상도 산업용 3D 메시 (1M~2.5M 점) |

> **Bonus — Next Frontier:** [**Poseidon** (Herde et al., ETH Zurich, NeurIPS 2024 · arXiv:2405.19101)](https://arxiv.org/abs/2405.19101)는 Multi-scale Operator Transformer와 시간 연속성(time-conditioned LayerNorm) + 반군(semi-group) 학습을 결합해, 소수의 데이터만으로 새로운 PDE에 빠르게 적응하는 **PDE Foundation Model** 패러다임을 열었습니다.

---

## 2. 각 이정표 논문 3줄 직관 요약

### ① DeepONet — 연산자 학습의 출발점 ([arXiv:1910.03193](https://arxiv.org/abs/1910.03193))
- **직관:** 물리 해답 $u(y)$를 기저함수들의 선형결합 $\sum_k b_k(\text{입력함수}) \cdot t_k(y)$으로 쪼개어, 계수 $b_k$는 **Branch Net**이, 공간 기저 $t_k(y)$는 **Trunk Net**이 따로 학습합니다.
- **장점:** 특정 격자에 묶이지 않고 원하는 임의의 좌표 $y$에서 즉시 해를 평가할 수 있습니다.
- **한계:** 복잡한 3D 형상 변화나 고주파 다중 스케일 유동을 단일 내적 구조로 표현하기에는 표현력과 확장성이 제한적입니다.

### ② FNO (Fourier Neural Operator) — 주파수 도메인의 혁명 ([arXiv:2010.08895](https://arxiv.org/abs/2010.08895))
- **직관:** PDE 해법의 핵심은 공간 전체에 걸친 그린 함수(Green's function) 적분인데, 컨볼루션 정리에 의해 **공간 적분 = 푸리에 공간에서의 단순 행렬 곱셈**이 됩니다.
- **장점:** 저해상도(예: $64\times 64$)로 학습한 뒤 고해상도($256\times 256$)에 그대로 추론하는 **Zero-shot Super-resolution**이 가능하고, 기존 수치해석 대비 최대 수천 배 빠릅니다.
- **한계:** FFT를 쓰기 때문에 **정규 직교 격자(Uniform Grid)**와 주기 경계 조건을 전제하며, 자동차·익형(airfoil) 같은 복잡한 비정형 3D 메시에는 직접 적용하기 어렵습니다.

### ③ GINO (Geometry-Informed Neural Operator) — 비정형 3D 형상과의 가교 ([arXiv:2309.00583](https://arxiv.org/abs/2309.00583))
- **직관:** 입력 3D 포인트 클라우드와 **Signed Distance Function(SDF)**을 이용해 **GNO(Graph Neural Operator)**가 국소 형상 정보를 정규 잠재 격자로 옮겨 담고, 그 위에서 **FNO**가 전역 유동을 푼 뒤 다시 원래 3D 메시로 되돌려줍니다.
- **장점:** 3D 자동차 공력 시뮬레이션 같은 대규모 가변 형상 문제에서 기존 대비 **~26,000배 속도 향상**과 높은 정확도를 입증했습니다.
- **한계:** 여전히 중간 잠재 공간이 정규 격자(FNO)에 의존하므로, 매우 얇은 경계층이나 복잡한 비주기 형상에서는 격자 해상도 제약이 남습니다.

### ④ Transolver ⭐ (Spotlight) — 아래 섹션에서 심층 해설 ([arXiv:2402.02366](https://arxiv.org/abs/2402.02366))

### ⑤ Transolver++ — 100만 포인트 산업 시뮬레이션 돌파 ([arXiv:2502.02414](https://arxiv.org/abs/2502.02414))
- **무엇이 문제였나?** Transolver를 수십만~백만 개 메시 점과 깊은 레이어로 키우면, 모든 슬라이스가 비슷해져 평균 풀링처럼 뭉개지는 **Homogeneous Physical States(슬라이스 붕괴)** 현상이 발생하고, 단일 GPU 메모리 한계(~70만 점)에 부딪힙니다.
- **어떻게 해결했나?**
  1. **Eidetic States**: 점마다 소프트맥스 온도 $\tau_i = \tau_0 + \text{Linear}(\mathbf{x}_i)$를 적응적으로 조절하는 **Ada-Temp**와 미분 가능한 이산 할당 **Gumbel-Softmax Rep-Slice**를 도입해, 완만한 영역은 순수한 1개 상태에, 급변하는 영역(충격파·박리점)은 복합 상태에 선명하게 매핑합니다.
  2. **Parallel Transolver++ & 이중 투영 제거**: 중복 특징 투영 $\mathbf{f}$를 제거해 **단일 GPU 수용량을 120만 점**으로 늘리고, 멀티 GPU 분산 시 전체 메시가 아니라 압축된 물리 토큰만 `All-Reduce`로 통신해 **32 GPU 기준 통신량을 단 0.25 MB(메시 크기와 무관한 상수!)**로 묶었습니다.
- **성과:** 6개 표준 벤치마크에서 Transolver 대비 **13% 추가 개선**, 최대 **250만 메시 포인트**(DrivAerNet++, 3D AirCraft) 산업 시뮬레이션에서 **20% 이상 성능 향상**을 달성했습니다.

---

## 3. ⭐ Spotlight 심층 직관 해설: Transolver (ICML 2024)

**논문:** *Transolver: A Fast Transformer Solver for PDEs on General Geometries*  
**저자:** Haixu Wu, Huakun Luo, Haowen Wang, Jianmin Wang, Mingsheng Long (Tsinghua University)  
**링크:** [arXiv:2402.02366](https://arxiv.org/abs/2402.02366) · [Official Code](https://github.com/thuml/Transolver)

### 한 문장 핵심 직관

> **10만 개의 메시 점이 서로 1:1로 대화($O(N^2)$)하는 대신, 비슷한 물리적 상태를 공유하는 점들끼리 $M$개(예: 64개)의 '물리 대표단(Physics-Aware Token)'으로 모여 전역 상호작용을 계산한 뒤, 그 결과를 다시 각 메시 점으로 되돌려준다.**

![Transolver Physics-Attention Manim Animation](./animation.gif)
*(3Blue1Brown 스타일 Manim 애니메이션 — 고화질 영상은 [`animation.mp4`](./animation.mp4)에서 확인할 수 있습니다.)*

---

### 왜 기존 방법들은 복잡한 메시에서 막혔을까?

1. **표준 Transformer의 $O(N^2)$ 장벽:** CFD 익형이나 3D 차체 표면 메시에는 보통 $N = 10{,}000 \sim 1{,}000{,}000$개의 점이 있습니다. 모든 점 쌍의 Attention을 구하면 메모리와 연산이 $N^2$으로 폭발합니다. 게다가 점 하나하나의 미세 좌표 노이즈에 압도되어 정작 중요한 물리 법칙을 놓치기 쉽습니다.
2. **FNO / 정규 격자 기반 모델의 형상 한계:** 푸리에 기저는 주기 경계와 균일 격자를 가정하므로, 불규칙한 3D 차체·날개 형상에서는 정확도가 급격히 떨어집니다.
3. **기존 선형 Transformer (Galerkin, Performer 등):** 계산량은 줄였지만 여전히 **원시 메시 점 수준**에서 근사 Attention을 수행하므로 물리적 구조에 대한 귀납 편향(inductive bias)이 약합니다.

---

### 핵심 메커니즘: Physics-Attention 3단계 해부

입력 메시의 각 점 $i \in \{1, \dots, N\}$은 좌표 $\mathbf{g}_i$와 관측 물리량 $\mathbf{u}_i$가 결합된 특징 벡터 $\mathbf{x}_i \in \mathbb{R}^C$를 가집니다.

#### Step 1. Slice — 메시 점들을 $M$개의 물리 상태 슬라이스로 소프트 배정
$$\mathbf{w}_i = \operatorname{Softmax}\big(\operatorname{Project}(\mathbf{x}_i)\big) \in \mathbb{R}^{1 \times M}, \qquad \mathbf{z}_j = \frac{\sum_{i=1}^{N} w_{i,j}\,\mathbf{x}_i}{\sum_{i=1}^{N} w_{i,j}} \in \mathbb{R}^{1 \times C}$$

- **기하학적·물리적 의미:**
  - $w_{i,j}$는 "$i$번 메시 점이 $j$번 물리 상태(예: 정체점 고압 영역, 익형 상부 고속 흡입 영역, 후류 와류 영역)에 얼마나 속하는가"를 나타내는 소속 확률($\sum_{j=1}^M w_{i,j} = 1$)입니다.
  - **핵심 통찰 (Remark 3.2):** 고전 FEM의 영역 분할(domain decomposition)은 공간적으로 인접한 덩어리만 자르지만, Transolver의 Slice는 **공간적으로 멀리 떨어져 있어도 물리적 역할이 같으면 같은 슬라이스로 묶습니다.** 예를 들어 주행 중인 자동차에서 **앞유리, 번호판, 헤드라이트**는 물리적으로 떨어져 있지만 모두 전면 항력(drag)을 받는 고압 영역이므로 자연스럽게 같은 슬라이스에 모입니다!
  - $\operatorname{Softmax}$를 슬라이스 축($M$)으로 적용해 가중치 엔트로피를 낮춤으로써 각 토큰 $\mathbf{z}_j$가 뚜렷한 물리 상태를 대표하게 만듭니다.

#### Step 2. Physics-Attention — $M$개 물리 토큰 간 전역 상호작용 ($O(M^2)$)
$$\mathbf{q}, \mathbf{k}, \mathbf{v} = \operatorname{Linear}(\mathbf{z}), \qquad \mathbf{z}' = \operatorname{Softmax}\!\left(\frac{\mathbf{q}\mathbf{k}^\top}{\sqrt{C}}\right)\mathbf{v}$$

- **기하학적·물리적 의미:**
  - 이제 시퀀스 길이가 $N = 100{,}000$이 아니라 $M = 32 \sim 64$입니다!
  - 표준 Self-Attention을 부담 없이 돌릴 수 있으며, **상류 정체점($z_1$) ↔ 상부 가속 유동($z_2$) ↔ 후류 와류($z_4$)** 사이의 비국소적(global) 물리 결합을 직접 학습합니다.

#### Step 3. Deslice — 갱신된 물리 상태를 각 메시 점으로 복원
$$\mathbf{x}'_i = \sum_{j=1}^{M} w_{i,j}\,\mathbf{z}'_j$$

- **기하학적·물리적 의미:**
  - Step 1에서 구해둔 동일한 소속 가중치 $w_{i,j}$를 재사용해, 갱신된 물리 상태 $\mathbf{z}'_j$를 모든 메시 점 $i$에 부드럽게 브로드캐스트합니다.
  - 어떤 점이 두 물리 경계 사이에 있다면($w_{i,1}=0.6, w_{i,2}=0.4$), 두 상태의 갱신값이 비율대로 자연스럽게 섞여 연속적인 물리장이 복원됩니다.

---

### 수학적 아름다움: Physics-Attention = 연속 적분 연산자!

Transolver 논문의 이론적 백미(Theorem 3.3 / Appendix A)는 **Slice → Attention → Deslice**가 단순한 휴리스틱이 아니라, Neural Operator의 핵심인 **연속 커널 적분 연산자**를 물리 상태 공간 $\Omega_s$로 변수 변환(change of variables)하여 몬테카를로 근사한 형태와 동치임을 증명한 것입니다:

$$\mathcal{G}(u)(\mathbf{g}) = \int_{\Omega} \kappa(\mathbf{g}, \boldsymbol{\xi})\,u(\boldsymbol{\xi})\,\mathrm{d}\boldsymbol{\xi} \;\approx\; \underbrace{\sum_{j=1}^{M} w_{i,j}}_{\text{Deslice}} \underbrace{\sum_{t=1}^{M} \alpha_{j,t}\,\mathbf{W}_v}_{\text{Attention on } M} \Bigg(\underbrace{\frac{\sum_{p=1}^{N} w_{p,t}\,u(\mathbf{g}_p)}{\sum_{p=1}^{N} w_{p,t}}}_{\text{Slice Token } \mathbf{z}_t}\Bigg)$$

- **복잡도 비교:**
  - 표준 Transformer: $O(N^2 C)$
  - **Transolver Physics-Attention:** $O(N M C + M^2 C) \approx O(N)$ (단 $M \ll N$, 보통 $M \in \{32, 64\}$)
- **기하 불변성:** Point-wise linear projection 기반이므로 2D 정규 격자, 비정형 삼각/사면체 메시, 3D 포인트 클라우드 어디에나 구조 변경 없이 그대로 작동합니다.

---

### 핵심 실험 결과 & 실무·연구 시사점

- **표준 벤치마크 6종 (Elasticity, Plasticity, Airfoil, Pipe, Navier-Stokes, Darcy):** FNO, U-NO, LSM, GNOT, OFormer 등 15+ 베이스라인 대비 일관된 SOTA 달성 (**평균 22% 상대 오차 개선**).
- **대형 공학 설계 문제 (ShapeNet-Car, AirfRANS):** 복잡한 3D 자동차 표면 압력·항력 및 고충실도 익형 유동(RANS)에서 압도적 정확도 달성.
- **OOD(Out-of-Distribution) 일반화:** 학습 때 보지 못한 레이놀즈 수(Reynolds number)와 받음각(angle of attack) 조건에서도 항력/양력 계수 **Spearman 순위 상관계수 ~99%** 유지 — 단순 암기가 아닌 일반화 가능한 물리 관계를 학습했음을 시사.
- **실무 선택 가이드:**
  - **정규 2D/3D 박스 격자 + 빠른 프로토타이핑** → `FNO` / `U-NO`
  - **수만~수십만 점 비정형 2D/3D 메시 (익형, 구조해석, 일반 CFD)** → `Transolver`
  - **100만 점 이상 초고해상도 산업용 CAD/CFD (전체 차체, 항공기) + 멀티 GPU** → `Transolver++`

---

## 4. 참고 논문 목록 (arXiv)

1. Lu, L., Jin, P., & Karniadakis, G. E. (2019/2021). *DeepONet: Learning nonlinear operators for identifying differential equations based on the universal approximation theorem of operators*. https://arxiv.org/abs/1910.03193
2. Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., & Anandkumar, A. (2020/2021). *Fourier Neural Operator for Parametric Partial Differential Equations*. https://arxiv.org/abs/2010.08895
3. Li, Z., Kovachki, N., Choy, C., Li, B., Kossaifi, J., Otta, S. P., Nabian, M. A., Stadler, M., Hundt, C., Azizzadenesheli, K., & Anandkumar, A. (2023). *Geometry-Informed Neural Operator for Large-Scale 3D PDEs*. https://arxiv.org/abs/2309.00583
4. Wu, H., Luo, H., Wang, H., Wang, J., & Long, M. (2024). *Transolver: A Fast Transformer Solver for PDEs on General Geometries*. https://arxiv.org/abs/2402.02366
5. Luo, H., Wu, H., Zhou, H., Xing, L., Di, Y., Wang, J., & Long, M. (2025). *Transolver++: An Accurate Neural Solver for PDEs on Million-Scale Geometries*. https://arxiv.org/abs/2502.02414
6. Herde, M., Raonić, B., Rohner, T., Käppeli, R., Molinaro, R., de Bézenac, E., & Mishra, S. (2024). *Poseidon: Efficient Foundation Models for PDEs*. https://arxiv.org/abs/2405.19101

*(Generated using the `literature-search-arxiv` skill and Manim Community v0.22.1.)*
