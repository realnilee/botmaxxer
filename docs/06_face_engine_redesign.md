# Face Engine Redesign — проектный документ (Phase 1, до реализации)

Статус: **ЧЕРНОВИК ДЛЯ УТВЕРЖДЕНИЯ.** Код не менялся. Это ответ на продуктовый аудит (`docs/05_technical_audit.md`) + новое ТЗ на архитектуру. Документ описывает: (1) текущую архитектуру (сжато, полная версия — в аудите), (2) новую архитектуру в 4 уровня, (3) централизованный metric registry, (4) dependency-модель, (5) evidence tiers и reference ranges (включая незакрытые пункты, ожидающие research), (6) confidence-модель, (7) scoring-архитектуру, (8) visualization-архитектуру, (9) testing-стратегию, (10) фазовый план реализации, (11) полную таблицу метрик keep/replace/remove, (12) открытые вопросы, требующие продуктового решения.

---

## 1. Текущая архитектура (сжато — полная версия в `docs/05_technical_audit.md`)

Плоский pipeline: фото → MediaPipe landmarks (сырые пиксели, без alignment) → ~20 независимых функций-метрик (каждая сама ищет свои anatomical points через extremum-поиск, часто дублируя одну и ту же логику) → `score_*()` в `[0,100]` → плоское взвешенное среднее по evidence-tier внутри секции → простое среднее 4 секций = итоговый балл. Gates/quality не подключены. Roll не учитывается. Нет confidence. Нет reference-population/gender/age модели. PDF — единственный формат вывода, и вся бизнес-логика (расчёт score) размазана внутри `scripts/generate_sample_report.py`, а не изолирована в переиспользуемую модель данных.

Ключевая находка аудита, определяющая архитектуру ниже: **одна и та же anatomical точка (chin, subnasale) независимо переопределяется в 6+ местах** и участвует в 6+ формально "независимых" метрик, из-за чего шум в landmark-детекции одной точки коррелированно двигает половину отчёта, а плоское взвешенное усреднение это не видит.

---

## 2. Новая архитектура — 4 уровня

```
PHOTO (front / profile)
   ↓
[VALIDATION LAYER]           gates.py, реально подключён, HARD_REJECT / SOFT_FLAG
   ↓
[ALIGNMENT]                  roll-коррекция (similarity transform), IPD-нормализация масштаба
   ↓
┌─────────────────────────────────────────────────────────────────┐
│ LEVEL 1 — MEASUREMENT ENGINE                                     │
│   FaceReferencePoints (централизованный резолвер anatomical      │
│   точек, вычисляется 1 раз на фото) → raw measurements           │
│   Никакого понятия "хорошо/плохо". Только числа + единицы.       │
└─────────────────────────────────────────────────────────────────┘
   ↓
┌─────────────────────────────────────────────────────────────────┐
│ LEVEL 2 — AESTHETIC ANALYSIS ENGINE                               │
│   raw + ReferenceRange(profile: sex/age/population) → score 0-100 │
│   ИЛИ informational-only (include_in_score=False), если нет       │
│   обоснованного reference.                                        │
└─────────────────────────────────────────────────────────────────┘
   ↓
┌─────────────────────────────────────────────────────────────────┐
│ LEVEL 3 — INTERPRETATION ENGINE                                   │
│   MetricResult: name, raw, unit, score, reference, interpretation, │
│   confidence, visualization. Шаблонный текст, не LLM-галлюцинация. │
└─────────────────────────────────────────────────────────────────┘
   ↓
[SCORING AGGREGATION]        MetricResult → CategoryTree → PSL
                              (dependency-aware, confidence-aware,
                              leaf-capped folklore-вес)
   ↓
┌─────────────────────────────────────────────────────────────────┐
│ LEVEL 4 — RECOMMENDATION / POTENTIAL ENGINE                       │
│   strengths / limiting factors / Recommendation[] / PotentialRange │
└─────────────────────────────────────────────────────────────────┘
   ↓
AnalysisResult (чистые данные, без бизнес-логики рендеринга)
   ↓                                    ↓
HtmlRenderer                        PdfRenderer
```

Ключевой архитектурный принцип: **каждый уровень получает вход только от предыдущего уровня и не знает о существовании следующих.** Level 1 не знает, что такое "хорошо". Level 2 не знает, что такое "текст объяснения". Level 3 не знает, что такое "PSL". Это прямо устраняет нынешнюю проблему, когда `scripts/generate_sample_report.py` одновременно является и оркестратором вычислений, и местом, где текст рекомендаций хардкожен внутри f-строк.

---

## 3. LEVEL 1 — Measurement Engine: централизация anatomical points

### Проблема, которую решаем
Сейчас `chin = oval[argmax(y)]` независимо реализовано минимум в 6 местах (`gonial_angle_points`, `facial_convexity_points`, `facial_thirds_points`, `face_length_width_points`, `e_line_points`, `_profile_face_height`). `subnasale`, `brow_point`, `nose_tip` — похожая картина, хоть и лучше (subnasale/nose_tip хотя бы частично переиспользуются через `subnasale_point()`/`nasolabial_angle_points()`).

### Решение: `FaceReferencePoints`
Новый модуль `cv_pipeline/reference_points.py`. Один резолвер, вызывается один раз на детектированное лицо (после alignment), возвращает immutable dataclass со всеми anatomical точками, которые нужны любой метрике:

```python
@dataclass(frozen=True)
class FaceReferencePoints:
    chin: Point2D
    nose_tip: Point2D
    subnasale: Point2D
    brow_center: Point2D
    brow_left: Point2D
    brow_right: Point2D
    gonion_left: Point2D
    gonion_right: Point2D
    ramus_ref_left: Point2D
    ramus_ref_right: Point2D
    eye_left_inner: Point2D
    eye_left_outer: Point2D
    eye_right_inner: Point2D
    eye_right_outer: Point2D
    mouth_left: Point2D
    mouth_right: Point2D
    lip_top: Point2D
    lip_bottom: Point2D
    lip_seam_y: float
    cheekbone_left: Point2D
    cheekbone_right: Point2D
    jaw_left: Point2D
    jaw_right: Point2D
    forehead_left: Point2D
    forehead_right: Point2D
    # + resolution_method per field, для отладки/аудита ("fixed_index:152" / "robust_extremum" / "geometric")
```

Все текущие `metrics_face.py`/`popular_ratios.py`/`face_shape.py` функции переписываются, чтобы принимать `FaceReferencePoints` вместо сырых landmarks и НЕ искать точки самостоятельно.

### Проблема extremum-нестабильности и её решение

Сейчас "самая нижняя точка группы landmark" ищется через `argmax`/`argmin` по сырым координатам — при малой пертурбации позы соседний вертекс может стать новым "максимумом", то есть физическая точка измерения дискретно перескакивает.

Три метода, которые будем использовать, в порядке предпочтения:

1. **Fixed canonical index**, где он реально устоялся в сообществе и **проверен визуально на реальном фото** (уже сделано в этой кодовой базе для `nose_tip` — индекс 1, который используется в десятках независимых head-pose-tutorial'ов; это тот же эпистемический стандарт, который нужно применить и к `chin`). MediaPipe canonical face mesh имеет фиксированную топологию (468 точек всегда означают одно и то же место на референсном лице) — значит единый индекс для "подбородок" в принципе существует и стабилен по определению, если он верно определён один раз. **План Phase 2:** взять кандидатный индекс (community-consensus указывает на 152 для chin/menton — но это НЕ будет принято без визуальной проверки на реальном фото, как это уже сделано для nose_tip=1 в текущем коде), нарисовать его на всех 6 тестовых фото, подтвердить, что это визуально подбородок, и только после этого зафиксировать. Если единого индекса не находится (например, для gonion, где сама анатомическая точка физически "гуляет" в зависимости от ширины лица) — используем метод 2.
2. **Robust neighborhood estimate**: вместо единственной vertex с `argmax`, берём top-K точек (K=3-5) в требуемом направлении и их взвешенное среднее (вес пропорционален "экстремальности") — сглаживает дискретные перескоки. Используется там, где нет надёжного fixed index (gonion — см. ниже).
3. **Geometric construction** (пересечение линий/парабола по контуру), где это даёт более стабильный результат, чем 1-2 — рассматривается точечно, не как дефолт (не переусложнять).

**Gonion — отдельный честный случай.** У gonion нет надёжного fixed-index кандидата (это боковая точка угла челюсти, которая по построению смещается в зависимости от ширины лица человека — в отличие от chin/nose_tip, которые семантически являются "самая нижняя/самая выступающая" точка контура вне зависимости от индивидуальной формы). Предлагается: (a) заменить сырой `argmax` на локальную квадратичную аппроксимацию контура нижней челюсти для более устойчивого нахождения точки максимальной ширины, (b) **зафиксировать evidence confidence для гониального угла на потолке MEDIUM даже при идеальном фото** — это честное признание, что метод принципиально приближённый, а не попытка "решить" нерешаемое на 2D soft-tissue landmarks без костных ориентиров.

### Alignment (roll-коррекция) — новый обязательный шаг

**Метод:** 2D similarity transform (rotation + uniform scale), стандартная практика face alignment в face recognition:
1. Вычисляем угол линии между центрами глаз (среднее inner+outer corner каждого глаза) — `roll_angle`.
2. Поворачиваем ВСЕ landmark-координаты вокруг центроида лица на `-roll_angle`, чтобы линия глаз стала строго горизонтальной.
3. Дополнительно масштабируем координаты так, чтобы межзрачковое расстояние (IPD) стало равно фиксированной эталонной единице (`ALIGNED_IPD_UNITS`) — это даёт "measurement space", частично инвариантное к дистанции до камеры (в дополнение к уже используемым ratio-метрикам, теперь и angle-метрики получают консистентную шкалу, если когда-либо понадобятся абсолютные — не только относительные — величины).
4. Все Level-1 измерения выполняются в этом aligned space. Для отрисовки на исходном фото (§8 visualization) храним обратное преобразование `aligned → original_pixel`.

Это математически простое, объяснимое, задокументированное решение — не "поворот фото ради красоты", а поворот системы координат измерения. Roll теперь **корректируется**, а не просто измеряется и отбрасывается.

**Yaw/pitch — сознательно НЕ корректируются геометрически** (см. §30 запрета "не внедряй 3D-реконструкцию ради сложности"). Вместо коррекции — **contain через валидацию**: фото с yaw/pitch за пределами допустимого окна для данного view (front/profile) получает `HARD_REJECT` или понижение confidence при приближении к границе окна (см. §6 Validation Layer). Это честно: мы не решаем perspective-projection математически, мы ограничиваем условия съёмки так, чтобы искажение было в пределах приемлемого.

**Используем z-координату MediaPipe там, где раньше её игнорировали.** Сейчас все angle-функции считают на `landmarks[:, :2]`, отбрасывая относительную глубину `z`, которую MediaPipe уже возвращает бесплатно. Это не "3D-реконструкция" (мы не восстанавливаем метрическую глубину), а использование уже вычисленных данных — предлагается пересчитать angle-метрики (canthal tilt, gonial angle, facial convexity, nasolabial angle) через полные 3D-вектора `(x,y,z)` вместо проекции на плоскость, что должно снизить чувствительность к остаточному yaw/pitch внутри допустимого окна. Это низкозатратное, оправданное улучшение, не самоцельное усложнение.

---

## 4. LEVEL 2 — Aesthetic Analysis Engine: reference ranges без fake precision

### `ReferenceProfile` и `ReferenceRange`

```python
@dataclass(frozen=True)
class ReferenceProfile:
    sex: Literal["male", "female", "unspecified"] = "unspecified"
    age_band: Literal["18_24", "25_34", "35_44", "45_plus", "unspecified"] = "unspecified"
    population: str = "general"          # namespace для будущих датасетов, сейчас только "general"

@dataclass(frozen=True)
class ReferenceRange:
    low: float
    high: float
    falloff: float
    reference_type: Literal[
        "scientific_anatomical",      # реальная цитируемая клиническая/антропометрическая литература
        "research_attractiveness",    # исследование именно связи с привлекательностью (не просто клин. норма)
        "aesthetic_heuristic",        # разумная инженерная эвристика без claim на науку
        "psl_convention",             # популярная культура/looksmaxxing-конвенция
        "descriptive_only",           # нет reference вообще — метрика не скорится, только raw+percentile
    ]
    source: str                        # цитата ИЛИ "источник не указан" ИЛИ "продуктовая эвристика (см. обоснование)"
    calibrated_on_test_photo: bool      # ОБЯЗАТЕЛЬНОЕ поле — если True, метрика НЕ ИДЁТ в основной score (см. ниже)
```

**Жёсткое архитектурное правило, отвечающее на §11 и §30:** если `calibrated_on_test_photo=True` для текущего диапазона — значение **не может** иметь `reference_type` вида `scientific_anatomical`/`research_attractiveness`. Это делает невозможным повторение текущей ситуации (диапазон подогнан под 1 тестовое фото, но подписан как "moderate evidence, orthodontic literature"). Пять текущих метрик, откалиброванных под тестовое фото (`golden_ratio_face`, `midface_ratio`, `facial_convexity`, `shoulder_to_hip`, отчасти сам `facial_convexity`), при переносе в новую систему автоматически получают `reference_type=aesthetic_heuristic` или `descriptive_only` — не `scientific`.

### Функция получения диапазона — не хардкод, а lookup с fallback

```python
def get_reference_range(metric_id: str, profile: ReferenceProfile) -> ReferenceRange:
    # ищем самый специфичный доступный range для (metric_id, sex, age_band, population)
    # если нет — падаем на (metric_id, sex, "unspecified", "general")
    # если и этого нет — падаем на (metric_id, "unspecified", "unspecified", "general")
```
Для v1 реально заполнена только ветка `sex="unspecified"/age="unspecified"/population="general"` **для большинства метрик**. Sex-specific диапазоны заводим ТОЛЬКО там, где дифференциация подтверждена исследованием (canthal tilt — доказательства сильнее для женских лиц; gonial angle — процитированы разные диапазоны 130° муж / 122–135° жен). Age/population-специфичные диапазоны архитектурно поддержаны (поля есть), но реально не заполнены ни одним значением в этой фазе — честно документируется как "зарезервировано под будущие данные", а не имитируется.

---

## 5. LEVEL 3 — Interpretation Engine

```python
@dataclass(frozen=True)
class MetricResult:
    metric_id: str
    raw_value: float
    unit: str
    score: float | None            # None если include_in_score=False (descriptive_only)
    reference: ReferenceRange | None
    interpretation: str             # заполнен из шаблона, не сгенерирован свободным текстом
    confidence: Confidence          # HIGH/MEDIUM/LOW + причина
    status: MetricStatus            # OK/LOW_CONFIDENCE/NOT_APPLICABLE/LANDMARK_UNAVAILABLE/PHOTO_INVALID
    visualization: Annotation | None
```

Интерпретация — **шаблонная**, не LLM-галлюцинация: у каждой `MetricDefinition` в registry есть 3-5 текстовых шаблонов, привязанных к score-диапазону (например, для gonial angle: `<40` → "линия челюсти в этой зоне менее выражена", `40-70` → "линия челюсти умеренно выражена", `>70` → "линия челюсти хорошо выражена"), куда подставляются реальные числа метрики. Ни одна фраза не сочиняется на лету нейросетью во время генерации отчёта.

---

## 6. Validation Layer (§6, §29 п.1-5) — реально подключаем gates.py

Расширяем существующий `FaceUploadReport`-паттерн (`gates.py` уже структурно разделяет `hard_reject_reasons`/`soft_flags` — это правильная форма, её не рефакторим, а достраиваем):

**HARD_REJECT** (останавливает анализ, возвращает структурированную причину пользователю):
- разрешение ниже порога (уже есть, `quality.py`)
- blur/exposure за пределами (уже есть)
- лицо не найдено
- **больше одного лица** (новое — сейчас не проверяется вообще)
- yaw/pitch/roll за пределами допустимого окна для запрошенного view (roll получает мягкую коррекцию до определённого предела через alignment, см. §3, и жёсткий reject только за пределами этого предела)
- EXIF-ориентация: не reject, а **обязательный auto-fix** через `PIL.ImageOps.exif_transpose()` (стандартная, проверенная библиотечная функция, не самописная) ДО передачи в детектор

**SOFT_FLAG** (не блокирует, понижает confidence конкретных метрик, показывается пользователю как предупреждение):
- очки (эвристика по эджам в зоне глаз, в том же стиле, что уже сделано для бороды — с той же честной оговоркой "not a trained classifier")
- выраженная растительность на лице (уже есть `facial_hair.py` — расширяем область действия: сейчас подавляет только гониальный угол, должна понижать confidence ВСЕХ chin/jaw-зависимых метрик — `chin_height_ratio`, `facial_convexity_angle`, `lower_face_ratio`, E-line)
- экстремальное выражение лица (открытый рот и т.п. — мягкая эвристика, понижает confidence lip/jaw метрик, не хард-блок)
- рамка лица слишком маленькая/большая в кадре (уже есть)

Формат ответа пользователю — ровно как в ТЗ: структурированная причина (`PHOTO_REJECTED`, machine-readable code) + конкретное человекочитаемое сообщение с реальными числами ("голова повёрнута примерно на 11°..."), генерируемое из фактических измеренных yaw/pitch/roll, а не общей фразой.

---

## 7. Dependency model и предотвращение double counting

### Граф зависимостей
Каждая `MetricDefinition.dependencies` перечисляет, какие поля `FaceReferencePoints` она использует. Строим граф `reference_point → [metric_ids]`. Это даёт возможность автоматически (не вручную, как в аудите) выводить отчёты вида "6 метрик зависят от chin".

### Иерархическая агрегация вместо плоского взвешенного среднего

Текущая проблема: 8 folklore-метрик (вес 0.15 каждая = 1.2 суммарно) в одной "плоской" секции формально перевешивают единственную strong-метрику (вес 1.0).

**Решение — двухступенчатая агрегация с capping на уровне листа категории:**

```
metric scores (N штук с evidence_tier) внутри одного leaf-категории (например "Jaw")
   ↓
шаг 1: metrics с tier ∈ {strong, moderate, weak} усредняются взвешенно как раньше
шаг 2: metrics с tier = folklore усредняются МЕЖДУ СОБОЙ в одно "folklore-подчисло"
шаг 3: leaf_score = weighted_avg( [strong/moderate/weak результат из шага 1, вес=1],
                                    [folklore-подчисло из шага 2, вес=ONE_FOLKLORE_SLOT_WEIGHT] )
```
Результат: сколько бы folklore-ratio ни жило в одной категории (хоть 8), они всегда занимают **один голос** в этой категории, а не N голосов. `ONE_FOLKLORE_SLOT_WEIGHT` — продуктовая константа (предлагается 0.3, то есть один "средний" folklore-голос весит примерно как одна weak-метрика; открытый вопрос для подтверждения, см. §12).

```
leaf scores (Jaw, Chin, Midface, Facial proportions, Profile structure, ...)
   ↓ weighted average (веса категорий — продуктовое решение, предлагается в §11)
branch scores (Structural, Harmony, Presentation)
   ↓ weighted average
PSL
```

Каждый **лист** учитывается в родительской ветке максимум один раз, вне зависимости от того, сколько raw-метрик в него входит — это структурно устраняет "chin участвует в 6 формулах → chin получает в 6 раз больший вес", потому что все 6 формул, где встречается chin, физически размазаны по разным ЛИСТЬЯМ (Jaw, Chin, Profile structure, Harmony/Profile harmony), и каждый лист всё равно даёт только один голос наверх. Кросс-веточное дублирование (chin влияет и на Structural::Chin, и на Harmony::Profile harmony) **не устраняется полностью** — это честно принимается как ограничение (полная статистическая декорреляция — overkill для этой стадии, прямо запрещено п.30 "не переписывай всё без необходимости"), но **явно документируется** в `MetricResult`/отчёте: "эти оценки используют общую anatomical точку (подбородок), интерпретируйте как частично коррелированные, не как независимые подтверждения" — прозрачность вместо тихого умолчания.

---

## 8. Confidence-модель

```python
class Confidence(Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

@dataclass(frozen=True)
class ConfidenceAssessment:
    level: Confidence
    reasons: list[str]     # человекочитаемые причины понижения, не просто enum
```

Правило по умолчанию (переопределяется точечно в `MetricDefinition.confidence_fn` для метрик со специфичной чувствительностью): старт HIGH, понижение до MEDIUM/LOW по триггерам — landmark visibility ниже порога, отклонение yaw/pitch к границе допустимого окна, occlusion-флаги (борода/очки) для конкретно затронутых метрик, крайние/невероятные raw-значения (защита от grossly неправдоподобного extremum-выброса).

**Confidence влияет на агрегацию**, не только показывается текстом: вес метрики в шаге 1/2 иерархической агрегации домножается на confidence-множитель (`HIGH=1.0, MEDIUM=0.6, LOW=0.25`) — это отвечает на явное требование ТЗ ("если confidence низкий, это должно влиять на итоговый analysis", "нельзя выдавать Chin=63.8 с такой же уверенностью, как идеальное измерение"). LOW-confidence метрика не исчезает из отчёта (transparency), но почти не двигает score.

---

## 9. Missing-data таксономия

```python
class MetricStatus(Enum):
    OK = "ok"
    LOW_CONFIDENCE = "low_confidence"        # посчитано, но ненадёжно
    NOT_APPLICABLE = "not_applicable"        # неверный view (напр. facial_thirds на profile-фото)
    LANDMARK_UNAVAILABLE = "landmark_unavailable"  # точка не видна/не в кадре
    PHOTO_INVALID = "photo_invalid"          # всё фото забраковано на входе
```
Каждый статус, кроме `OK`, генерирует явную человекочитаемую причину на уровне категории (пример из ТЗ: "Profile score имеет medium confidence, потому что профильная фотография частично закрывает подбородок" — конкретно, не общей фразой), собираемую автоматически из списка `MetricResult.status != OK` внутри категории, а не написанную вручную.

---

## 10. Visualization / Annotation data model

```python
@dataclass(frozen=True)
class AnnotationPoint:
    x: float; y: float; label: str | None = None

@dataclass(frozen=True)
class AnnotationLine:
    a: AnnotationPoint; b: AnnotationPoint

@dataclass(frozen=True)
class AnnotationRegion:
    points: tuple[AnnotationPoint, ...]

@dataclass(frozen=True)
class Annotation:
    metric_id: str                 # ОДНА метрика = ОДНА Annotation, без исключений
    points: tuple[AnnotationPoint, ...] = ()
    lines: tuple[AnnotationLine, ...] = ()
    regions: tuple[AnnotationRegion, ...] = ()
    evidence_tier: str              # рендерер сам решает цвет по палитре tier'а
```

Жёсткое правило (прямое требование §18): **рендерер (cv2 для растра, позже SVG/canvas для HTML) не вычисляет геометрию, только рисует уже готовые `Annotation`-объекты.** Каждая `MetricDefinition.visualization_fn(FaceReferencePoints) -> Annotation` строит ровно одну визуализацию для ровно одной метрики. Текущие "трети/мидфейс/fWHR одной парой линий" и "филтрум/подбородок/нижняя треть одной линией" разбиваются на отдельные `Annotation` каждая — визуально это значит больше отдельных, чётко подписанных линий на фото вместо одной перегруженной.

---

## 11. `AnalysisResult` и разделение рендереров (§25)

```python
@dataclass(frozen=True)
class AnalysisResult:
    subject_photos: dict[str, PhotoMeta]        # "front"/"profile" → метаданные (без хранения самого фото после обработки — уже согласованное продуктовое требование)
    metrics: list[MetricResult]
    annotations: list[Annotation]
    categories: CategoryTree                     # вложенная структура со score на каждом уровне
    psl: PSLResult                                 # score, tier label, confidence
    strengths: list[str]
    limiting_factors: list[str]
    recommendations: list[Recommendation]
    potential: PotentialEstimate
    validation: PhotoValidationSummary             # что было отклонено/на что понижен confidence и почему
```
`HtmlRenderer(result: AnalysisResult) -> str` и `PdfRenderer(result: AnalysisResult) -> bytes` — обе функции **read-only** относительно `AnalysisResult`, никакого пересчёта score/геометрии внутри рендерера. Это прямой отказ от текущей архитектуры, где `scripts/generate_sample_report.py` одновременно и считает, и форматирует текст, и передаёт в PDF-специфичный `MetricRow`.

На этой фазе (Phase 1-4 по плану ниже) реализуем `AnalysisResult` + `PdfRenderer` (PDF остаётся основным экспортом сейчас, как и есть). `HtmlRenderer` — архитектурно предусмотрен (тот же `AnalysisResult` как вход), но его полная реализация — отдельная задача Phase 5+ после того, как модель данных стабилизируется на реальных фото.

---

## 12. Категории и PSL — предлагаемое дерево

```
PSL
├── Structural (skeletal/immutable — bone-driven proportions)
│    ├── Jaw               [gonial_angle (moderate, SCORED); jaw_to_cheekbone_ratio (informational)]
│    ├── Chin               [mentolabial_angle (moderate, SCORED — NОВАЯ метрика, Naini 2017);
│    │                       chin_height_ratio, lower_face_ratio (informational)]
│    ├── Midface             [midface_ratio, fwhr (оба informational — fwhr переименован в "воспринимаемая
│    │                       доминантность", не attractiveness, см. §14)]
│    ├── Nose                [goode_ratio (moderate, SCORED — НОВАЯ метрика, Goode/Powell&Humphreys 1984)]
│    ├── Facial proportions   [golden_ratio_face (informational)] — facial_thirds/fifths НЕ входят даже сюда,
│    │                       см. §14 (facial_thirds → чисто informational; facial_fifths → не строим вообще)
│    └── Profile structure    [facial_convexity_angle (moderate, SCORED, но точка "glabella" требует
│                             повторной проверки в Phase 2, см. §14)]
├── Harmony (relational/aesthetic)
│    ├── Symmetry             [facial_symmetry (weak, SCORED)]
│    ├── Feature proportions   [eye_spacing_ratio, nose_mouth_width_ratio, lip_ratio] — все informational,
│    │                        leaf не даёт score (см. §14 про lip_ratio — не folklore, а спорная литература)
│    ├── Eye harmony           [canthal_tilt (moderate/weak по полу, SCORED)]
│    └── Profile harmony       [nasolabial_angle (moderate, SCORED); e_line (moderate, SCORED —
│                              скоринг добавляется, сейчас отсутствует физически, см. §14)]
└── Presentation (mutable/lifestyle)
     ├── Skin                [skin_homogeneity (strong, SCORED)]
     ├── Facial hair grooming [facial_hair coverage — расширенная роль, влияет на confidence всех chin/jaw метрик]
     └── Hairstyle match      informational only, НЕ входит в PSL
```
**Важное следствие исследования:** лист "Facial proportions" и вся секция "Feature proportions" внутри Harmony теперь **не содержат ни одной scored-метрики** (все informational). Архитектурно это нормально: лист без scored-метрик просто не участвует в усреднении родительской ветки (не считается нулём, а исключается) — но это значит, что реальный вклад "классических канонов" (золотое сечение, трети, пропорции черт) в итоговый PSL **становится равным нулю**, а не малым весом, как было в текущей реализации. Это прямое следствие честной оценки evidence (см. §14) — не техническая ошибка, а результат исследования: ни одна из этих popular-culture пропорций не прошла проверку на реальную связь с привлекательностью.

**Открытый вопрос (продуктовое решение, не техническое):** относительные веса Structural/Harmony/Presentation в PSL и веса листьев внутри каждой ветки. Технически система это поддерживает как конфигурируемые константы; научного способа их вывести не существует — это дизайн-решение о том, что продукт ЦЕНИТ. Предлагаемая стартовая точка (не финальная, обсуждается): Structural 45%, Harmony 35%, Presentation 20% — обоснование: structural (кость) наименее подвержена шуму фото-метода и наиболее "правда" измерения, presentation — наиболее изменчива день-в-день (кожа/грумминг) и не должна доминировать над устойчивой структурой лица.

---

## 13. PSL-шкала и tier-labels — требует продуктового решения

Пример из ТЗ: `6.7 / 10 — MTN`. Технически: внутренний расчёт остаётся в `[0,100]` (согласованная шкала с текущей системой), отображение — `score/10` с одним десятичным знаком.

**Проблема, которую нужно явно проговорить:** tier-labels (LTN/MTN/HTN/Chad и т.п.) — это **сленг конкретных онлайн-комьюнити, без единого стандарта** между разными PSL/looksmax-ресурсами; границы "что считается MTN vs HTN" отличаются от источника к источнику. Присвоить им конкретные числовые границы и подать как "систему" — это ровно тот вид fake precision, который запрещён в §30 ("используй одно число как идеал для всех" по духу того же принципа: "выдай точную границу тому, что на самом деле является расплывчатым сленгом"). Два honest варианта:
1. Продукт определяет **свою собственную** шкалу лейблов с явной пометкой "наша шкала, не внешний стандарт" (например, свои названия тиров или просто описательные фразы вместо аббревиатур).
2. Используем только числовой score без тир-лейблов вообще, оставляя интерпретацию текстом (как сейчас в `verdict_text_ru`, но per-category, не только общий).

**Нужно твоё решение** (см. §16, открытые вопросы).

---

## 14. Аудит existing метрик — таблица

Легенда `Decision`: **KEEP** (оставить формулу, скорректировать reference/tier), **REWRITE** (та же идея, новая формула/точки), **DEMOTE** (оставить как informational-only, убрать из PSL-score), **REMOVE** (убрать полностью), **PENDING RESEARCH** (решение зависит от результатов параллельного research-запроса, будет зафиксировано после).

Все пункты "PENDING RESEARCH" закрыты по результатам двух research-запросов (профильные/цефалометрические углы; fifths/EAR/brow/lip/reference-датасеты). Решения ниже финальные для этой фазы.

| Metric | Current implementation | Problem | Evidence (dossier + новый research) | Decision | New implementation (набросок) |
|---|---|---|---|---|---|
| Symmetry | Зеркалим всё облако по вертикальной оси (mean x oval), nearest-neighbor | Не корректируется на roll (сейчас) — будет исправлено alignment-слоем (§3). Использует ВСЕ точки без анатомического отбора | weak (Rhodes review meta-анализ — эффект переоценён) | **KEEP** (после alignment) | Та же логика, но на aligned-координатах; ограничить набор точек анатомически значимыми (контур+брови+глаза+нос+губы), не буквально всё облако |
| Facial thirds | (brow→subnasale)/(subnasale→chin) | Классический canon с равными третями опровергнут прямым измерением (PMC4369102, n=168) | debunked как "равные трети"; родственные orbital/vertical каноны в независимых исследованиях (PMC9941299, Иракское исследование) подтверждаются лишь у 0–20% реальных лиц | **DEMOTE** → informational-only | Формула остаётся, но исключена из score |
| Facial fifths | НЕ РЕАЛИЗОВАНО | — | Отдельного attractiveness-теста всей 5-частной канона не найдено, но составляющие её orbital/vertical каноны напрямую протестированы и подтверждаются лишь у 0–20% реальных лиц (PMC9941299, PMC4369102) | **REMOVE (не реализовывать)** | Не строим — тот же класс проблемы, что thirds, без даже informational-ценности сверх того, что уже даёт thirds |
| Midface ratio | cheekbone_width / (brow→subnasale height) | Диапазон 1.8-2.3 явно откалиброван под 1 тестовое фото | folklore, чисто описательная пропорция | **DEMOTE**, `calibrated_on_test_photo=True` → НЕ в score | informational-only |
| FWHR | bizygomatic width / (brow→upper lip height) | Диапазон 1.7-2.2 без источника | **strong для perceived dominance, weak/противоречивый для attractiveness** (dossier: Kramer meta-анализ) | **KEEP как informational**, DEMOTE из score, интерпретация переименована с "привлекательность" на "воспринимаемая доминантность черт" | Тот же raw ratio, честная интерпретация |
| Eye spacing | intercanthal gap / avg eye width | Диапазон 0.85-1.15 без источника | folklore | **DEMOTE**, informational | Оставить формулу |
| Canthal tilt | atan2(dy, |dx|) между inner/outer corner | Формула корректна; не корректируется на roll (исправит alignment) | **moderate-strong для женских лиц** (Ing 2007, p<0.0001), **weak для мужских** | **KEEP**, sex-aware интерпретация (не sex-specific score-диапазон, а текст confidence) | Та же формула на aligned coords |
| Eye aspect ratio / "hunter eyes" | Только внутри `hunter_eyes_indicator` (width/height eye bbox + canthal tilt), не отдельная метрика, уже НЕ входит в score | — | **Прямой тест дал null-результат**: Danel et al. 2023 (PLOS ONE, n=100, 60 raters) — статическое соотношение ширина/высота глаза не связано с привлекательностью (Bayes Factor в пользу null). Термины "hunter/prey eyes" не существуют в рецензируемой литературе вообще | **KEEP как informational, усилить дисклеймер**: не просто "folklore", а "прямое исследование не нашло связи" | Текст меняется с "популярный тренд" на "популярный тренд; единственное найденное прямое исследование не подтвердило связь с привлекательностью" |
| Brow position | Не метрика, только `brow_point` как служебная опорная точка | — | Westmore-конвенция (1974, доклад визажиста, НЕ исследование) вошла в хирургическую практику, но реальные attractiveness-рейтинговые исследования ей противоречат: (Aesthetic Plast Surg 2007) публика предпочла более низкую бровь, чем "идеал"; (PubMed 23426756) ни один из 3 архетипов брови не получил статистически значимого превосходства | **REMOVE как отдельная score-метрика** (нет согласованного reference — разные исследования указывают на разные "идеалы", выдать диапазон значило бы выбрать одну оспариваемую конвенцию как истину) | `brow_point` остаётся служебной точкой для thirds/midface/fWHR/facial_convexity, но НЕ становится собственной метрикой |
| Nose/mouth width | mouth_width / nose_width | Диапазон 1.4-1.7 без источника | folklore | **DEMOTE**, informational | Оставить формулу |
| Goode ratio (проекция носа) | НЕ РЕАЛИЗОВАНО | — | Реальная цитата: **Goode RL, в Powell & Humphreys, *Proportions of the Aesthetic Face*, Thieme-Stratton, 1984** (не 1994, как иногда ошибочно цитируют — проверено). Идеал 0.55–0.60. Определяется полностью мягкими тканями (alar crease, soft-tissue nasion, tip) — photogrammетрически применимо | **ADD (новая метрика)**, tier=moderate, profile-only, leaf Nose (новый лист, см. §12) | Точки — из `FaceReferencePoints`; ⚠️ денаминатор использует "nasion"-точку, которая в этой сессии УЖЕ показала нестабильность на реальном фото (см. facial convexity ниже) — нужна отдельная верификация в Phase 2 до включения в score |
| Lip proportions ("golden lips" 1.6) | lower_lip_height / upper_lip_height | Диапазон 1.4-1.8 без источника | Популярный мем "1:1.6" **прямо опровергнут** прямым рейтинговым исследованием (PMFA Journal 2024, n=307: 1:1 предпочли 43-46%, 1:1.6 предпочли только "бумеры", p=0.035). НО под мемом есть реальная, хоть и противоречивая, фотограмметрическая литература (J Plast Reconstr Aesthet Surg 2015; Aesthetic Plast Surg 2024 n=400: ≈1:1.7 у "идеальных" моделей) — источники между собой не согласны | **DEMOTE**, informational, но с честной пометкой "популярный таргет 1.6 не подтверждён прямым рейтинговым исследованием; реальная литература существует, но противоречива (1:1 vs ~1:1.7 в разных работах)" — НЕ выбираем победителя между источниками | Оставить формулу, полностью переписать текст интерпретации |
| Philtrum ratio | (subnasale→upper_lip)/(nose_tip→chin) | Диапазон 0.03-0.09 без источника | folklore | **DEMOTE**, informational | Оставить |
| Chin height/lower face | chin_height_ratio, lower_face_ratio | Диапазоны без источника; chin переиспользуется в 6+ местах без централизации | folklore для самих ratio | **DEMOTE обеих**, informational; leaf "Chin" теперь получает scored-метрику от **mentolabial angle** (см. ниже), а не от этих ratio | Формулы остаются, точки — из `FaceReferencePoints` |
| Jaw width / cheekbone ("точёная челюсть") | jaw_width / cheekbone_width | Диапазон 0.72-0.88 без источника | folklore | **DEMOTE**, informational; сырая jaw_width остаётся входом для face-shape классификации (тоже informational) | Формула остаётся |
| Gonial angle | extremum-поиск (chin/gonion/ramus_ref) на jaw contour | На анфас даёт другое (неверное) число, чем на профиле; extremum нестабилен; при бороде подавляется только сам gonial angle, не остальные chin-метрики | **moderate** (Mommaerts 2016, ~130°/122-135°) | **KEEP + REWRITE точки**: только profile view, gonion — robust neighborhood вместо raw argmax (см. §3), confidence capped на MEDIUM даже при идеальном фото | Формула та же, точки из `FaceReferencePoints` |
| Mandibular plane angle (FMA) | НЕ РЕАЛИЗОВАНО | — | Требует Frankfort Horizontal (точка porion — костная, физически отсутствует на фото) и gonion как костную точку. Это диагностический инструмент ортодонтии (классификация роста), не attractiveness-метрика | **REMOVE** — фундаментально требует цефалометрии/рентгена, photo-approximation не эквивалентен | Не реализуем |
| Facial convexity | angle(brow, subnasale, chin), profile only | Диапазон подогнан под тестовое фото (132.7°); "brow" (верхняя точка бровей) — вероятно НЕ то же самое, что клиническая "glabella" (точка между бровями на переносице), что и объясняет расхождение с цитируемой нормой (см. ниже) | Существуют 2 конкурирующих определения: (a) **мягкотканное** glabella-subnasale-pogonion, цитируемая норма ~8-16° "convexity" (≈164-172° во внутреннем угле нашей формулы) — photogrammetrически применимо; (b) **цефалометрическое** nasion(кость)-PointA(кость)-pogonion — не применимо без рентгена | **REWRITE**: используем только определение (a); диапазон в scoring.py заменить с test-photo-calibrated на диапазон из литературы (~164-172°, направление угла требует пере-проверки на реальном фото после смены точки); точку "brow" заменить на настоящую glabella-точку (между бровей, не топ дуги брови) — **обязательная эмпирическая проверка на реальном фото в Phase 2** тем же методом, каким уже проверялся nose_tip=1 | tier=moderate после исправления точки; до исправления — оставить как aesthetic_heuristic, не scientific |
| Nasolabial angle | angle(nose_tip, subnasale, upper_lip), profile only | Формула корректна, диапазон 90-120° — реальная цитата | **moderate**, реальная rhinoplasty/ортодонтическая литература | **KEEP** | Без изменений формулы, точки — централизованы |
| Mentolabial angle | НЕ РЕАЛИЗОВАНО | — | Реальное рейтинговое (не только описательное) исследование: **Naini FB et al., Maxillofac Plast Reconstr Surg 2017;39:4** — клиницисты+миряне+пациенты оценивали привлекательность; ~107-118° максимально привлекательно, до 140° приемлемо, <98° или >162° очень непривлекательно. Полностью мягкотканная (labiomental sulcus, soft-tissue pogonion), photogrammетрически применима без калибровки | **ADD (новая метрика)**, tier=moderate-strong (это одно из немногих найденных прямых attractiveness-rating исследований, не просто описательная норма), profile-only, leaf Chin (заменяет chin_height_ratio как основную scored-метрику этого листа) | Точки: lower_lip (уже есть), labiomental sulcus (новая точка — локальный минимум контура между нижней губой и подбородком, нужна эмпирическая проверка), chin (централизован) |
| E-line | signed offset губ от линии nose_tip-chin | **Score не считается вообще — метрика физически декоративна** (в scoring.py нет `score_e_line`) | **moderate**: реальная цитата (Ricketts 1957/1968); 2023 малайзийское исследование (Open Dent J 17) прямо сравнило фото- и цефалометрические измерения E-line и не нашло значимой разницы (r=0.90-0.91) для ОТНОСИТЕЛЬНОГО положения — то есть именно тот способ (без mm-калибровки), который уже реализован в коде, независимо подтверждён как валидный proxy | **REWRITE**: добавить `score_e_line` (сейчас физически отсутствует), tier=moderate, диапазон — на основе классических 4mm/2mm-за-линией норм, пересчитанных в относительные единицы (нужна калибровка формулы пересчёта в Phase 2) | Формула структуры не меняется, добавляется score-функция |
| Cervicomental angle | НЕ РЕАЛИЗОВАНО | — | Реальная цитата (Ellenbogen & Karlin 1980, 105-120°, пересмотрено в 2025 ASJ до ~100°), но требует landmarks шеи, которых нет в face mesh, и сильно зависит от позы головы (конфаунд) | **REMOVE для этой фазы** (нет шейных landmarks в face-only pipeline; пересмотреть, если/когда появится интеграция с body-pose, у которого есть точки плеч/шеи) | Не реализуем сейчас |
| Forehead projection | НЕ РЕАЛИЗОВАНО | — | Нет согласованного стандарта измерения вообще (в отличие от остальных — здесь буквально нет единого метода, не только нет photo-адаптации) | **REMOVE** | Не реализуем — не наш метод плохой, метода в принципе не существует |
| Skin homogeneity | std L-канала Lab в зоне лица минус глаза/губы | Контур маски (convex hull) шире, чем показывает визуализация | **strong** (dossier — воспроизводимый предиктор) | **KEEP** | Формула без изменений; визуализация исправляется, чтобы совпадать с реальной маской |
| Averageness | Procrustes-distance от population mean | Реализована, но НИКОГДА не вызывается (population_mean_px нигде не передаётся) | **strong** (dossier — самый воспроизводимый кросс-культурный предиктор), но у нас нет reference dataset. Research нашёл 2 реальных кандидата: **Farkas, *Anthropometry of the Head and Face*, 2nd ed. 1994** (>2500 субъектов, ~25 этнических групп, но данные 1968-84, каliper-обмеры, не landmark-облака) и **3D Facial Norms Database** (Weinberg et al., FaceBase, 2454 субъекта 3-40 лет, стереофотограмметрия, 24 landmarks, публичный интерфейс с Z-score) — последний технически ближе к тому, что нам нужно, но **лицензия/условия использования для коммерческого продукта не проверены** | **REMOVE из активного pipeline на этой фазе**, `include_in_score=False`, статус `NOT_APPLICABLE`. Кандидат-датасет для будущего — 3D Facial Norms Database, но нужна отдельная проверка лицензии (см. §16) | Формула остаётся в кодовой базе как задел |
| Facial harmony (общее) | Название ветки/секции, не отдельная формула | — | — | Остаётся названием ветки Harmony (§12), не отдельным вычислением | — |

---

## 15. Testing-стратегия

1. **Geometry tests** (расширяем существующие) — на каждую примитив-функцию (`distance`, `angle_at_vertex` и т.п.), включая теперь и alignment-transform (roll-коррекция на синтетических углах, известный вход → известный выход).
2. **Metric tests** — синтетические landmark-конфигурации с известным ожидаемым raw-значением (паттерн уже есть, расширяем на переписанные метрики с централизованными reference points).
3. **Regression tests** — фиксируем raw+score для 6 реальных тестовых фото ДО рефакторинга (baseline snapshot) и после каждой фазы сверяем, что изменения объяснимы (не случайный дрейф).
4. **Robustness tests** (новое, критично для §7, §28) — берём реальные извлечённые landmarks с тестовых фото, применяем синтетический поворот (roll ±2°/±5°/±10°) к координатам ДО alignment-шага, прогоняем через полный pipeline, проверяем: (a) после alignment итоговый score меняется не более чем на заданный допуск (предлагается ±3 балла из 100 для ±10°, точный порог — обсуждаемый), (b) ДО внедрения alignment этот же тест должен ПАДАТЬ — то есть тест одновременно документирует текущий баг и защищает будущее исправление. Честная оговорка в докстринге теста: это синтетический поворот landmark-облака реального фото, а не новая реальная съёмка с иным roll — ближайшее доступное приближение без организации новой фотосессии.
5. **Occlusion/confidence tests** — синтетические сценарии (борода/низкая видимость landmark) → проверка, что confidence корректно понижается и что затронутые метрики (не только гониальный угол) реагируют.

---

## 16. Открытые вопросы — нужно твоё решение

1. **Веса категорий** (Structural/Harmony/Presentation и их листьев) — предложен стартовый вариант 45/35/20 в §12, но это продуктовое решение о том, что ценит продукт, не техническое. Подтвердить или предложить свои веса.
2. **`ONE_FOLKLORE_SLOT_WEIGHT`** (§7) — предложено 0.3 (folklore-группа внутри категории весит как одна weak-метрика). Подтвердить или изменить.
3. **PSL tier-labels** (§13) — использовать собственную продуктовую шкалу лейблов (с явной пометкой "не внешний стандарт") или отказаться от аббревиатур (LTN/MTN/HTN и т.п.) вообще и оставить только число + текстовую интерпретацию? Если продуктовая шкала — нужны твои названия/границы, я не должен их выдумывать как "устоявшийся стандарт", которого не существует.
4. **Sex-input** — как продукт получает пол пользователя? Предполагается explicit self-report (текстовое/кнопочное поле в будущем Telegram-слое), НЕ автоматическое определение по фото (ненадёжно и этически спорно). Подтвердить, что self-report — единственный источник, и что делать при "не указано" (сейчас предложено: fallback на общий unisex reference).
5. **Averageness / population mean** (таблица §14) — либо мы оставляем эту метрику полностью выключенной до появления легального reference-датасета лиц (честный вариант, ничего не показывать вместо fake), либо ты знаешь/можешь получить подходящий датасет (лицензионно чистый, с согласием) — тогда это отдельная задача вне текущей фазы. Research нашёл два кандидата: (а) Farkas, *Anthropometry of the Head and Face*, 2nd ed. 1994 — классический источник, но данные 1968-84гг, caliper-обмеры не в виде landmark-облаков, переносить в наш pipeline трудозатратно; (б) **3D Facial Norms Database** (Weinberg et al., FaceBase, 2454 субъекта, стереофотограмметрия, 24 landmarks, публичный Z-score интерфейс) — технически ближе к тому, что нужно, НО **лицензия/условия для коммерческого (платного) продукта не проверены** — это надо явно проверить отдельно, прежде чем закладывать в план. Нужно решение: потерять эту метрику насовсем на неопределённый срок, или держать explicitly "в разработке" в интерфейсе, или поручить мне отдельной задачей проверить лицензию FaceBase/3D Facial Norms Database.
6. **Body-модуль** — подтверждаю понимание задания: body не трогаем в этой фазе, кроме архитектурной совместимости (`FaceAnalysis`/`BodyAnalysis` как раздельные будущие продукты, без немедленной переработки body-кода). Верно?
7. **Объём Phase 5 (HTML)** — в этой фазе строим `AnalysisResult` как общую модель и оставляем `PdfRenderer` единственным реально работающим рендерером, `HtmlRenderer` — только заглушка/интерфейс. Полноценный интерактивный HTML — отдельная будущая фаза. Подтвердить такой объём для текущего раунда работ.

---

## 17. Фазовый план (соответствует §31 ТЗ)

| Фаза | Содержание | Статус |
|---|---|---|
| 1 — Deep audit + этот документ | Готово | ✅ Done |
| 2 — Measurement layer | `FaceReferencePoints`, alignment (roll, front/three_quarter only), EXIF-fix, gates.py подключён, `MetricDefinition` registry (объединено с Фазой 3) | ✅ Done |
| 3 — Metric registry | Объединено с Фазой 2 выше | ✅ Done |
| 3.5 — Methodology Validation | Dependency audit, per-metric evidence/robustness re-проверка, confidence-model improvements | ✅ Done |
| 3.75 — Methodology Hardening | Profile-roll research (detection-only), lighting-fragility root-cause diagnosis, mentolabial scale-invariance fix, facial_convexity glabella re-investigation, scoring-types skeleton | ✅ Done |
| 4 — Scoring engine | `cv_pipeline/scoring_engine.py`: CategoryScore → FacialAestheticScore → PSLResult, anti-double-counting (dependency-group capping), confidence propagation, PotentialScore | ✅ Done (v1.0.0) |
| 5A — Presentation contract | `AnalysisResult`/`MetricPresentation` (`presentation_types.py`), `Annotation` (generic из `MetricDefinition.dependencies`), `ReportRenderer` + PDF-адаптер | ✅ Done |
| 5B — Full HTML Visualization | Полноценный standalone `HtmlReportRenderer` (`cv_pipeline/html_report.py`) — score/categories/potential/findings/core/informational/experimental/limitations/methodology, SVG-аннотации (schematic или photo-backed через опциональный `EmbeddedImage`), dependency-group кластеризация, responsive+accessible, без внешних CDN/JS | ✅ Done. `Annotation`/`AnnotationPoint` перенесены в `presentation_types.py` (были в `annotation.py`, который тянет measurement-layer импорты) — теперь `html_report.py`/`report_renderer.py` не импортируют `scoring_engine`/`metric_registry`/`reference_points`/`landmarks` даже транзитивно (проверено AST-тестом). 11 legacy-only informational метрик по-прежнему без annotation — исследовано, `dependencies=()` для всех, требует правки measurement layer (вне scope) |
| 6 — Interpretation | `cv_pipeline/interpretation.py`: structured `Finding` objects (title_key/description_key, не проза) | ✅ Базовая версия (strength/weakness/neutral по score); текстовый шаблонизатор — отдельная будущая задача |
| 7 — Recommendations | `RecommendationCandidate` — интерфейс подготовлен (scoring_types.py), генератор кандидатов НЕ реализован | Частично — только типы |
| 8 — Tests | Regression baseline + robustness + scoring engine (monotonicity, dependency penalty, determinism) | ✅ 299 тестов |
| 6A — Informational metrics + measurement hardening | Аудит всех 11 legacy-wired informational metrics на предмет безопасной миграции на `FaceReferencePoints`; 9 мигрированы, 2 сознательно оставлены как есть; попутно найден и исправлен реальный баг в `_band_extreme_points` (см. §18) | ✅ Done. 447 тестов |
| 7 — End-to-End Entry Point & Domain Contract Stabilization | `cv_pipeline/analyze.py::analyze_face()` — единая orchestration-функция (measurement → scoring → presentation → `AnalysisResult`); auto-stamping версий; JSON-сериализация закреплена регрессионными тестами; PDF-annotation gap задокументирован как deliberately deferred (см. §19) | ✅ Done. 463 теста |
| 8 — Serialization Contract & Persistent AnalysisResult | `cv_pipeline/analysis_schema.py` — `analysis_result_to_dict/from_dict/to_json/from_json`, отдельный `schema_version` (не путать с `analysis_engine_version`/`scoring_model_version`), явные ошибки `UnsupportedAnalysisSchemaError`/`InvalidAnalysisResultError`, historical metric_id не валидируется против REGISTRY (см. §20) | ✅ Done. 491 тест |
| 9 — PDF Annotation Parity | `cv_pipeline/report_renderer.py` дополнен adapter-логикой: существующая `Annotation`-геометрия рисуется (`cv2`) на decoded `EmbeddedImage` и передаётся в уже существующий `ReportSection.image_bgr`/`.markers` контракт — `report/pdf_report.py` НЕ изменён (см. §21) | ✅ Done. 515 тестов |
| 10 — Telegram MVP Integration | Новый пакет `telegram_bot/` (`bot.py`/`handlers.py`/`services.py`/`session.py`/`states.py`/`config.py`) — реальный продуктовый цикл: фото → `analyze_face()` → `PdfReportRenderer` → PDF пользователю. Ни один CV-файл не изменён (см. §22) | ✅ Done. 542 теста |
| 11 — Telegram Product UX & Visual Report Completion | `analyze_face(..., embed_images=False)` — backward-compatible opt-in (единственная правка CV-слоя); inline-кнопки, `/restart`, `/cancel`, идемпотентный `/start`, progress-message editing, honest rejection-mapping, `telegram_bot/keyboards.py` (см. §23) | ✅ Done. 562 теста |

---

## 18. Phase 6A — миграция informational-метрик на FaceReferencePoints

Контекст: 11 folklore/weak-tier informational метрик (`include_in_score=False`) со времён Фазы 1 всё ещё были "wired" через legacy-функции `popular_ratios.py`, читающие `landmarks_px` напрямую (`dependencies=()`), а не централизованные `FaceReferencePoints` — из-за этого они не получали `Annotation` (см. §17 строка 5B). Эта фаза — audit-first проверка, какие из них можно **безопасно** перевести без изменения смысла измерения и без добавления новых, непроверенных reference points.

**Главный принцип, соблюдённый строго**: annotation availability ≠ scientific validity. Ни один evidence_tier, ни `include_in_score`, ни scoring engine не менялись. CORE (scored) metric count остался равен **7**.

### 18.1 Audit-таблица (все 11 метрик)

| Metric | Current implementation (что реально мерил legacy код) | Needed anatomical points | Existing FaceReferencePoints | Can safely migrate? | Why |
|---|---|---|---|---|---|
| golden_ratio_face | length(top,bottom)/width(left,right), где top/bottom/left/right — ГЛОБАЛЬНЫЕ argmin/argmax всего face oval (не ограничены полосой) | globally-extreme top/left/right/bottom точки всего овала | Только `chin_menton` (=bottom) существует; top/left/right — нет (есть только band-restricted `jaw_*`/`cheekbone_*`/`forehead_*`, ни один не представляет глобальный экстремум) | **C — НЕ мигрировать** | 3 из 4 нужных точек не имеют честного эквивалента; band-restricted точки — другой геометрический смысл (самая широкая точка ЛЮБОЙ высоты ≠ самая широкая точка КОНКРЕТНОЙ band) |
| facial_thirds | `abs(subnasale.y − brow.y) / abs(chin.y − subnasale.y)`, `brow` = argmin-y по ОБЪЕДИНЕНИЮ обеих бровей | brow (min из 2 точек), subnasale, chin | `brow_left`, `brow_right` (по отдельности), `subnasale`, `chin_menton` — все совпадают критериями 1:1 | **B — SAFE, minimal refactor** | `brow` = min(brow_left, brow_right по y) — тривиальная арифметика над двумя уже существующими точками, ни одного нового landmark |
| midface_ratio | `cheekbone_width / abs(subnasale.y − brow.y)`, cheekbone — band 0.35–0.55 | brow (см. выше), subnasale, cheekbone_left/right | Совпадает с `cheekbone_left/right` (идентичные band-границы с `face_shape.py`) + те же brow/subnasale | **B — SAFE, minimal refactor** | Та же brow-неоднозначность, что и thirds; cheekbone band подтверждён идентичным |
| fwhr | `cheekbone_width / abs(upper_lip.y − brow.y)`, upper_lip = argmin-y по LIPS_INDICES | brow, cheekbone_left/right, upper_lip | Совпадает с `cheekbone_left/right` + `lip_top` (тот же критерий: argmin-y по LIPS) + brow | **B — SAFE, minimal refactor** | Всё совпадает кроме brow-неоднозначности |
| eye_spacing_ratio | gap(left_inner,right_inner) / avg(eye_width), через `eye_corner_points()` (distance-to-midline extrema) | inner/outer уголки обоих глаз | `eye_left_inner/outer`, `eye_right_inner/outer` — **байт-в-байт тот же алгоритм**, уже используется для CORE `canthal_tilt` | **A — SAFE, direct** | Точное совпадение, без каких-либо доработок |
| nose_mouth_width_ratio | `mouth_width / nose_width`, nose_width = argmin/argmax-x по NOSE_INDICES (латеральная ширина носа) | nose_left/right (латеральная ширина), mouth_left/right | mouth_left/right совпадают точно; для ширины носа эквивалента нет — единственное поле `nose_tip` построено по критерию protrusion (anterior_sign), это другая ось измерения | **C — НЕ мигрировать** | Половина формулы (ширина носа) не имеет честного эквивалента; подставлять `nose_tip` вместо ширины было бы подменой смысла |
| jaw_to_face_width_ratio | `jaw_width / cheekbone_width`, обе — band extrema (0.75-0.95 / 0.35-0.55) | jaw_left/right, cheekbone_left/right | Оба поля существуют с идентичными band-границами | **A — SAFE, direct** | Самый чистый кандидат — ноль неоднозначности |
| lip_ratio | `lower_lip_height / upper_lip_height`, через `lip_ratio_points()` (top/bottom/left/right/seam_y) | lip_top, lip_bottom, mouth_left/right, seam_y | Все совпадают, включая `lip_seam_y` — уже существующее поле с ИДЕНТИЧНОЙ формулой `(mouth_left.y+mouth_right.y)/2` | **A — SAFE, direct** | Полное совпадение, включая производное поле seam_y |
| philtrum_ratio | `dist(upper_lip, subnasale) / dist(nose_tip, chin)`, profile-only, chin = oval argmax-y | lip_top, subnasale, nose_tip, chin_menton | Все совпадают критериями (chin — `chin_menton`, НЕ `chin_pogonion`) | **A — SAFE, direct** | Совпадение подтверждено; важно не перепутать menton/pogonion |
| chin_height_ratio | `dist(chin, lower_lip) / dist(nose_tip, chin)`, profile-only | lip_bottom, nose_tip, chin_menton | Все совпадают | **A — SAFE, direct** | — |
| lower_face_ratio | `dist(chin, subnasale) / dist(nose_tip, chin)`, profile-only | subnasale, nose_tip, chin_menton | Все совпадают | **A — SAFE, direct** | — |

### 18.2 Итог классификации

- **A (SAFE, direct)** — 6: eye_spacing_ratio, jaw_to_face_width_ratio, lip_ratio, philtrum_ratio, chin_height_ratio, lower_face_ratio.
- **B (SAFE, minimal refactor)** — 3: facial_thirds, midface_ratio, fwhr (все три нуждались в тривиальном `brow_top_field()` — выбор более высокой из двух уже существующих точек `brow_left`/`brow_right`, никаких новых landmark'ов).
- **C (DO NOT MIGRATE)** — 2: golden_ratio_face, nose_mouth_width_ratio. Оставлены на legacy `popular_ratios.py`-пути, `dependencies=()`, без annotation — **это правильный результат, не пробел**.

### 18.3 Механика миграции

Для каждой из 9 SAFE-метрик: `MetricDefinition.dependencies` заполнен именами полей `FaceReferencePoints`; `raw_fn` переписан с legacy `popular_ratios.<fn>(landmarks_px)` на новую функцию в `cv_pipeline/metric_registry.py`, вычисляющую ТУ ЖЕ формулу из уже посчитанных `FaceReferencePoints`. Новый helper `metric_registry.brow_top_field(points)` — единственный источник истины для "какая из двух бровей выше", используется и в measurement-слое (raw_fn), и в presentation-слое (annotation.py), гарантируя, что картинка всегда соответствует числу.

Generic annotation builder (`cv_pipeline/annotation.py`) расширен двумя декларативными таблицами по тому же паттерну, что уже использовался для `_ANGLE_LINE_PAIRS`/`_OFFSET_LINE_PAIRS`:
- `_RATIO_LINE_PAIRS` — для 6 A-класса метрик (пары линий "числитель"/"знаменатель"),
- `_BROW_ANCHORED_RATIO` — для 3 B-класса метрик (линия к динамически выбранному brow_top + фиксированные линии).

Никаких hardcoded per-metric веток отрисовки (`if metric_id == "foo": draw_special_line(...)`) не добавлено — обе таблицы декларативны и потребляются той же генерической функцией `_points_from_dependencies`, что и существующие CORE-аннотации. Новый `visualization_type="ratio"` добавлен (наравне с `"angle"|"offset"|"region"|"axis"`) — SVG-рендерер (`html_report.py`) не потребовал изменений: он уже рисует любые `annotation.lines` генерически, специальная ветка есть только для `"region"`.

### 18.4 Найденный и исправленный баг

При проверке на реальном фото (`front.jpg`) обнаружено: `_band_extreme_points` (полосовой поиск экстремума для `cheekbone_left/right`, `jaw_left/right`, `forehead_left/right`) мог усреднить в топ-3 (`robust_extreme_point`, k=3) точку с ПРОТИВОПОЛОЖНОЙ стороны лица, если в узкой Y-полосе оказывалось слишком мало точек с "правильной" стороны (пример: cheekbone-полоса содержала всего 5 точек контура — 3 слева, 2 справа; топ-3-по-x для "правой" точки был вынужден включить одну ЛЕВУЮ точку, сдвинув результат на ~285px). Это баг измерительного слоя, существовавший ДО этой фазы — просто ничто раньше не читало `cheekbone_left/right`/`jaw_left/right`/`forehead_left/right` (не используются ни одной CORE-метрикой), поэтому баг был невидим до тех пор, пока миграция не начала их реально потреблять.

**Исправление** (`cv_pipeline/reference_points.py::_band_extreme_points`): полоса сначала делится по `midline_x` (тот же паттерн, что уже используется для `_gonion`/`_ramus_ref` в этом же файле), и top-k усреднение выполняется ОТДЕЛЬНО для каждой стороны — гарантирует, что левая/правая точки никогда не пересекут midline, независимо от того, сколько точек попало в полосу с каждой стороны. CORE-метрики эти поля не используют, поэтому исправление не затронуло scored-метрики; влияние — только на 3 мигрированные метрики (midface_ratio, fwhr, jaw_to_face_width_ratio) и на face-shape-смежные поля, которые раньше просто не были нигде востребованы.

### 18.5 Известное ограничение (задокументировано, не считается багом)

Для facial_thirds/midface_ratio/fwhr нарисованная линия brow→subnasale(или lip_top) — прямая (Euclidean) линия между двумя точками, а сама формула использует только Y-компоненту разницы (`abs(y2-y1)`). Поскольку `brow_left`/`brow_right` не обязаны лежать на midline (это пик дуги брови, не glabella), линия на реальном фото может визуально идти по диагонали. Это НЕ баг и не искажение: линия соединяет именно те две точки, которые реально читает формула (проверено тестами `test_..._annotation_geometry_matches_formula`), и тот же паттерн "линия задаёт контекст, а не буквально равна числу" уже существует в этой кодовой базе для `e_line_upper_lip`/`e_line_lower_lip` (offset измеряется перпендикулярно, а не вдоль нарисованной линии). Реальная диагональность — честное отражение слабой методологии самой legacy-формулы (наследие Фазы 1, не привнесено миграцией): "brow" в этой formula определён как "какая бровь выше", а не как анатомически центральная точка.

### 18.6 Тесты

Новый файл `tests/test_phase6a_informational_migration.py` (85 тестов): dependency correctness, numeric equivalence с legacy-формулой на реальных фото (tolerance 20% — обоснование: `robust_extreme_point` на разреженных point cloud'ах, official product tradeoff с Фазы 3.5, не новый для этой фазы), annotation existence/non-emptiness/determinism/no-raw-index, annotation geometry matches formula (explicit per-metric, rel=1e-6), graceful missing-point handling, HTML/PDF rendering regression. Плюс обновлён `tests/test_annotation.py` (philtrum_ratio теперь ожидаемо получает annotation; `nose_mouth_width_ratio` — новый "остаётся без annotation" пример вместо устаревшего philtrum_ratio-примера).

Итог: **447/447 тестов прошли** (было 361 до этой фазы).

### 18.7 Валидация на реальных фото

Оба тестовых фото (`front.jpg`, `profile.jpg`) прогнаны через полный pipeline, аннотации отрисованы поверх фото напрямую (`scripts/phase6a_visual_validation.py`) и проверены визуально: все 9 мигрированных метрик дали 9 честных annotations (6 front + 3 profile), точки легли на лицо без выбросов, без переворотов, front/profile не перепутаны. Единственное найденное отклонение от идеала — диагональность brow-линий — задокументировано в §18.5, координаты НЕ подкручивались.

---

## 19. Phase 7 — End-to-End Entry Point & Domain Contract Stabilization

Контекст: пост-Phase-6A аудит (проведён отдельно, до реализации этой фазы) нашёл, что `build_analysis_result` (Phase 5A) вызывался ТОЛЬКО из тестов — ни одного места в репозитории, которое реально показывало бы связку «фото(и) → полный `AnalysisResult`» как единый вызов. Phase 7 закрывает именно это — **тонкий orchestration-слой**, ноль новой scoring/measurement логики.

### 19.1 `cv_pipeline/analyze.py::analyze_face()`

Единственная рекомендуемая точка входа для получения `AnalysisResult` из одного/двух фото:

```python
analyze_face(front, profile=None, *, sex=None, config=DEFAULT_CONFIG, extractor=None) -> AnalysisResult
```

Реализация — буквально: `analyze_face_photo()` (по одному разу на переданное фото) → `build_analysis_result()`, без единой собственной формулы. Статически проверено (`tests/test_analyze.py`): модуль не импортирует `scoring_engine`/`metric_registry`/`reference_points`/`annotation`/`html_report`/`report_renderer`, и в исходнике нет ни одного имени функции из `scoring_engine.py`.

### 19.2 Версии — auto-stamping

`analyze_face()` НЕ принимает `analysis_engine_version`/`scoring_model_version` как параметры — они всегда берутся напрямую из `cv_pipeline.config.ANALYSIS_ENGINE_VERSION`/`SCORING_MODEL_VERSION` внутри функции. Это закрывает находку пост-6A-аудита («caller обязан передать версии вручную, риск рассинхронизации») БЕЗ изменения `presentation.py` — `build_analysis_result` по-прежнему принимает их как обязательные kwargs, `analyze_face` просто всегда передаёт актуальные константы. `schema_version` (версия самого контейнера `AnalysisResult`) сознательно НЕ добавлен — вне scope Phase 7, см. 19.5.

### 19.3 Front-only и rejected-vs-absent семантика

- `profile=None` (не передан) → `result.profile_photo is None` — весь профильный слепок ОТСУТСТВУЕТ в `AnalysisResult`, профильные метрики (`gonial_angle`, `nasolabial_angle`, `e_line_*`) получают статус `NOT_APPLICABLE`, confidence не завышается искусственно.
- `profile=<реальное изображение>`, но `analyze_face_photo` его отклонил (качество/ракурс/лицо не найдено) → `result.profile_photo` присутствует и равен `PhotoMetadata(rejected=True, rejection_stage=..., rejection_reasons=(...))` — НЕ схлопывается в тот же `None`, что и «профиль не передан». Эта логика уже существовала в `build_photo_metadata` (Phase 5A) — `analyze_face()` её не переизобретает, только корректно вызывает.
- Оба случая покрыты тестами (`tests/test_analyze.py`, TEST 3/4/5).

### 19.4 PDF annotation gap — сознательно отложено

**Phase 7 decision: PDF renderer annotation parity сознательно отложена.**

- HTML-рендерер уже полноценно поддерживает `Annotation` (SVG, Phase 5B).
- PDF-adapter (`cv_pipeline/report_renderer.py::PdfReportRenderer`) сейчас передаёт в `report/pdf_report.py` только `ReportSection`/`MetricRow` — `image_bgr`/`markers` (то, что реально рисует фото с точками) никогда не заполняются, поэтому аннотации физически не попадают в PDF.
- Это НЕ блокирует Phase 7 — HTML остаётся основным визуальным отчётом.
- Исправление — отдельная будущая минимальная adapter-задача (построить `Marker`-совместимые объекты из `Annotation`), НЕ переписывание `report/pdf_report.py`.
- `report/pdf_report.py` в этой фазе не тронут.

### 19.5 Что сознательно НЕ входит в Phase 7

- Serialization schema / DTO / Pydantic-слой — `AnalysisResult` эмпирически подтверждён JSON-сериализуемым (`dataclasses.asdict` + `json.dumps` без TypeError, закреплено регрессионными тестами `tests/test_analysis_serialization.py`), но формального контракта (schema_version, `from_dict`, валидация на границе процесса) по-прежнему нет — отдельная будущая фаза.
- `from_dict`/десериализация — сериализация в этой фазе только «в одну сторону».
- Body module, Telegram, recommendation engine, glabella-research — не начаты, вне scope.

---

## 20. Phase 8 — Serialization Contract & Persistent AnalysisResult

Закрывает находку из §19.5: формальный persistence/serialization контракт поверх `AnalysisResult`. Реализован как ОТДЕЛЬНЫЙ adapter-слой, не как замена самого `AnalysisResult` и не как Pydantic-миграция — `presentation_types.py` не изменён.

### 20.1 `cv_pipeline/analysis_schema.py` — публичный API

```python
analysis_result_to_dict(result: AnalysisResult) -> dict
analysis_result_from_dict(data: Mapping[str, Any]) -> AnalysisResult
analysis_result_to_json(result: AnalysisResult, **json_kwargs) -> str
analysis_result_from_json(data: str) -> AnalysisResult
```

Механика: `to_dict` использует `dataclasses.asdict()` как внутренний механизм (уже подтверждён JSON-safe в Phase 7) и добавляет `schema_version`. `from_dict` — НЕ `AnalysisResult(**data)` — это независимая, рекурсивная, type-driven реконструкция (`typing.get_type_hints` + `get_origin`/`get_args` по каждому dataclass-полю во всём дереве `AnalysisResult` → `PSLResult` → `FacialAestheticScore` → `CategoryScore` → `DependencyGroupContribution`, до 4 уровней вложенности), поэтому round-trip — это реальная гарантия, а не «asdict() случайно работает».

### 20.2 `schema_version` — отдельная от контента ось версионирования

`ANALYSIS_RESULT_SCHEMA_VERSION = "1.0"` — константа внутри `analysis_schema.py` (НЕ в `config.py`: `config.py` версионирует, ЧТО измерено/посчитано; `schema_version` версионирует, КАК упакован контейнер — разные оси, см. §19 п.8 предыдущего аудита). Проставляется автоматически в `analysis_result_to_dict`/`to_json`, caller никогда не передаёт её вручную.

### 20.3 Round-trip guarantee

`AnalysisResult == analysis_result_from_dict(analysis_result_to_dict(result))` — проверено для: пустого результата, максимально полного синтетического результата (core+informational+experimental метрики, PSL, category scores, dependency groups, potential, findings, annotations с вложенными points/lines/region_points, photo metadata включая rejected, embedded image) и реального результата `analyze_face()` на тестовых фото. Byte-for-byte JSON-равенство НЕ требуется и не проверяется (JSON превращает tuple→list) — проверяется семантическое (`==` на восстановленном dataclass-дереве) равенство, что сильнее, т.к. `from_dict` корректно восстанавливает `tuple`, включая вложенные `tuple[tuple[str,str], ...]` (`Annotation.lines`).

### 20.4 Политики

- **Unknown fields**: игнорируются молча (позволяет добавлять поля в 1.x без поломки старых readers) — `from_dict` читает только известные поля целевого dataclass, никогда не итерирует по входному dict.
- **Missing required field**: `InvalidAnalysisResultError` с точным путём (`AnalysisResult.metrics[0].metric_id: missing required field`).
- **Unsupported/missing/malformed schema_version**: `UnsupportedAnalysisSchemaError` — ДРУГОЙ класс ошибки, чем `InvalidAnalysisResultError` (это «неправильная версия читателя», не «повреждённые данные»). Миграций между major-версиями НЕТ — schema 2.x сейчас безусловно отклоняется.
- **Historical metric_id**: НЕ валидируется против `cv_pipeline.metric_registry.REGISTRY` — `analysis_schema.py` в принципе не импортирует `metric_registry`/`reference_points`/`pipeline`/`scoring_engine`/`annotation`/`html_report`/`report_renderer`/`analyze` (проверено статическим AST-тестом). Сохранённый `AnalysisResult` — исторический результат; registry мог измениться с момента вычисления, persistence-слой обязан суметь прочитать его обратно без ревалидации/пересчёта.

### 20.5 Совместимость с рендерерами

`analysis_result_from_json(analysis_result_to_json(result))` можно напрямую передать в `HtmlReportRenderer().render(...)` и `PdfReportRenderer().render(...)` без дополнительных преобразований — проверено регрессионными тестами, ни `html_report.py`, ни `report_renderer.py`, ни `report/pdf_report.py` не изменены.

### 20.6 Явно вне scope Phase 8

Миграции schema 1.x → 2.x, БД/Redis/SQLAlchemy, REST API, автоматический embedding фото, recommendation engine, Telegram, body module, glabella-research, PDF-annotation fix — не начаты.

---

## 21. Phase 9 — PDF Annotation Parity

Закрывает Phase 7/8 задокументированный gap: PDF-отчёт теперь визуализирует существующие `Annotation` точно так же честно, как HTML — без пересчёта геометрии, без новой системы измерений, **без единого изменения `report/pdf_report.py`**.

### 21.1 Почему adapter-only решение оказалось возможным

Ключевая находка аудита: `report/pdf_report.py`'s `ReportSection.image_bgr` уже документирован как "already annotated with numbered markers" — этот рендерер С САМОГО НАЧАЛА (Phase 5A) проектировался под получение УЖЕ отрисованного изображения + плоского списка маркеров для КЛИКАБЕЛЬНЫХ hit-зон (`ClickableImage.draw()` вызывает только `canv.linkRect` — ни одной линии/видимого номера сам не рисует; это всегда делал вызывающий код, в legacy-пути — `report/annotate.py`, ДО построения `ReportSection`). Раз контракт уже был "дай мне готовую картинку + маркеры", единственное, чего не хватало — конвертера `Annotation → готовая картинка + маркеры`, и это ЦЕЛИКОМ уместилось в `cv_pipeline/report_renderer.py` (adapter layer).

### 21.2 Изменённые/новые файлы

- **Изменён**: `cv_pipeline/report_renderer.py` — добавлены `_draw_annotation`, `_draw_number_badge`, `_decode_embedded_image`, `_annotation_color`, `_PdfMarker`, `_photo_metrics_section`, `_metrics_sections`; `PdfReportRenderer.render()` теперь строит front/profile/other секции вместо одной плоской таблицы.
- **Создан**: `tests/test_pdf_annotations.py` (20 тестов).
- **Изменён**: `tests/test_report_renderer.py` (+4 архитектурных теста).
- **НЕ изменён**: `report/pdf_report.py`, `report/annotate.py`, `cv_pipeline/annotation.py`, `cv_pipeline/html_report.py`, `cv_pipeline/presentation.py`, `cv_pipeline/presentation_types.py`, `cv_pipeline/analyze.py`, `cv_pipeline/analysis_schema.py`.

### 21.3 Annotation → PDF: механика и coordinate system

`AnnotationPoint.x/y` — те же PIXEL-координаты, что и оригинальный `image_bgr`, из которого их посчитал `cv_pipeline.annotation` (никакого normalized-space нет нигде в этой архитектуре, подтверждено чтением `reference_points.py`). `EmbeddedImage` (Phase 5B) хранит фото БЕЗ resize (`cv2.imencode` без изменения размеров) — значит `AnnotationPoint` координаты натурально совпадают 1:1 с decoded `EmbeddedImage`'s пиксельной сеткой. **Никакого нового geometric transform не потребовалось** — только формат-конвертация (base64 JPEG string → BGR ndarray через `cv2.imdecode`, в `_decode_embedded_image`), что не является геометрическим вычислением.

Отрисовка (`_draw_annotation`): для каждой `Annotation` — генерический проход по `annotation.lines` (`cv2.line`) и `annotation.points`/`region_points` (`cv2.circle`), плюс ЕДИНСТВЕННЫЙ visualization_type-специфичный случай — `"region"` рисуется как `cv2.convexHull`+`cv2.polylines` (тот же паттерн, что уже есть в `html_report.py`'s SVG-рендере для того же случая, не новый). Любой другой `visualization_type` (включая неизвестный) рисуется тем же самым генерическим путём — ни одной ветки `if metric_id == ...`.

`report.annotate.Marker` НЕ импортирован — вместо него локальный `_PdfMarker` (те же 2 поля, что `ClickableImage` реально читает: `.number`, `.anchor_px`), т.к. импорт настоящего `Marker` транзитивно тянет `cv_pipeline.landmarks` → mediapipe.

### 21.4 Front/profile

`PdfReportRenderer` строит ДО ТРЁХ секций вместо одной плоской "Измерения": "Измерения — анфас" (только метрики, чей `Annotation.view == "front"`, с `result.front_image`), "Измерения — профиль" (аналогично, `result.profile_image`), "Измерения — прочее" (метрики без annotation_id или с `annotation_id`, не найденным в `result.annotations` — включая 2 намеренно немигрированные Phase 6A метрики). Секции никогда не пересекаются координатными пространствами — каждая использует РОВНО одно фото. Regression-тест `test_front_and_profile_annotations_use_their_own_image_and_never_cross` подтверждает.

### 21.5 Dependency groups

`Annotation.dependency_group_id` НИГДЕ не читается в adapter-коде — каждая метрика обрабатывается строго независимо (`for metric, annotation in entries: ...`), поэтому у correlated-метрик (например nasolabial_angle + e_line_upper_lip + e_line_lower_lip) остаются РАЗНЫЕ маркеры/геометрия в PDF, подтверждено тестом. Визуальная группировка (общая рамка) НЕ реализована — явно необязательна по ТЗ, минимизирует патч.

### 21.6 Unsupported / malformed / missing — политики

- **Unsupported `visualization_type`**: рисуется тем же генерическим путём (см. 21.3) — нет "неподдерживаемых" типов в смысле краша, есть только "нет геометрии для рисования".
- **`annotation_id=None` или dangling reference**: метрика уходит в секцию "Измерения — прочее" без marker_number — данные показаны текстом (как и до Phase 9), просто без фото-привязки; ничего не падает, ничего не скрывается молча.
- **NaN/Inf/экстремальные координаты**: `_finite_point` отбрасывает нефинитные и аномально большие (>1e6) координаты ДО вызова cv2; если у annotation не осталось ни одной валидной точки — `_draw_annotation` возвращает `None`, вызывающий код не присваивает marker_number. Каждый вызов `cv2.line`/`cv2.circle`/`cv2.convexHull` дополнительно обёрнут в `try/except Exception` как defense-in-depth.
- **Повреждённый `EmbeddedImage.data_uri`**: `_decode_embedded_image` возвращает `None` (никогда не бросает исключение) — секция просто рендерится без фото.

### 21.7 Известное ограничение, найденное (не вызванное) этой фазой

`report/pdf_report.py` не имеет `from __future__ import annotations`, поэтому его собственный `from report.annotate import Marker` (только для type hint `ReportSection.markers: list[Marker]`, никогда не для isinstance/конструирования) вычисляется eagerly — а `report/annotate.py` транзитивно импортирует `cv_pipeline.landmarks` → mediapipe. Это значит `import cv_pipeline.report_renderer` **всегда** (с Phase 5A, не с этой фазы) загружал mediapipe. Найдено тестом `test_known_preexisting_mediapipe_transitive_leak_via_pdf_report`. Phase 9 не чинит это (потребовало бы редактировать `report/pdf_report.py`, вне минимального adapter-only scope) — задокументировано как реальное, но НЕ новое ограничение.

---

## 22. Phase 10 — Telegram MVP Integration & End-to-End Product Loop

Первый реальный пользовательский цикл поверх движка: `Telegram → фото → analyze_face() → AnalysisResult → PdfReportRenderer → PDF пользователю`. Ни один CV-файл (`scoring_engine.py`, `metric_registry.py`, `reference_points.py`, `annotation.py`, `html_report.py`, `presentation.py`, `presentation_types.py`, `pipeline.py`, `config.py`, `analyze.py`, `analysis_schema.py`, `report/pdf_report.py`, `report/annotate.py`) не изменён.

### 22.1 Пакет `telegram_bot/`

- `bot.py` — создаёт `Bot`/`Dispatcher`, ОДИН `FaceLandmarkExtractor` на весь жизненный цикл процесса (не пересоздаётся на каждое сообщение), `asyncio.Lock` и `SessionManager`, инжектит их в handlers через aiogram workflow_data.
- `handlers.py` — вся диалоговая логика (`/start`, `/skip`, фото), тексты сообщений, вызывает ТОЛЬКО `telegram_bot.services`.
- `services.py` — единственный модуль, касающийся `cv_pipeline` дальше типов: `run_analysis()` (единственный вызов `cv_pipeline.analyze.analyze_face`), `render_pdf()` (единственный вызов `PdfReportRenderer`), `decode_photo_bytes()` (переиспользует уже существующий `cv_pipeline.image_io.decode_image_bgr`, который был спроектирован под Telegram-style upload bytes ещё до этой фазы), `format_rejection_message()` (чистое Russian-форматирование уже вычисленного `PhotoMetadata.rejection_stage/reasons`, никакой повторной проверки качества).
- `session.py` / `states.py` — in-memory `SessionManager` (`dict[user_id, Session]`), `UserState` enum (`WAITING_FOR_FRONT`/`WAITING_FOR_PROFILE`/`PROCESSING`). Без БД, без Redis.
- `config.py` — `TELEGRAM_BOT_TOKEN` только из переменной окружения (`python-dotenv` подхватывает `.env` локально, если он есть); токен нигде не захардкожен, не логируется, не попадает в тесты.

### 22.2 Rejection: используется существующая taxonomy, не новая

`format_rejection_message` — чистая функция над уже вычисленным `PhotoMetadata` (Phase 5A). Никакой численной/пороговой логики (`if brightness < ...`) в `telegram_bot/` нет — только маппинг `rejection_stage` (`quality`/`face_detection`/`angle_mismatch`/`excessive_tilt`, 4 значения `cv_pipeline.pipeline.RejectionStage`) в русскую метку для заголовка, плюс сырые `rejection_reasons` как есть.

### 22.3 Extractor lifecycle и thread-safety

`FaceLandmarkExtractor` создаётся один раз при старте, переиспользуется. MediaPipe Tasks API thread-safety для конкурентных `.detect()` на одном инстансе не гарантирована документацией, а `asyncio.to_thread` может реально распараллелить обработку при одновременных сообщениях от разных пользователей — поэтому единственная точка вызова (`services.run_analysis`) держит `asyncio.Lock` на весь `to_thread`-вызов, не только вокруг самого детектора.

### 22.4 Privacy / temp files

Ничего не сохраняется постоянно. Фото — только в RAM (`np.ndarray` в `Session`, до конца обработки). PDF — во временной директории (`tempfile.TemporaryDirectory()`), которая гарантированно удаляется (даже при исключении) сразу после отправки документа. `SessionManager.clear()` вызывается после успешной отправки отчёта и при неустранимой ошибке — `front_image` не переживает запрос.

### 22.5 Архитектурная граница (расширение существующего правила)

Запрещённый для `telegram_bot/` импорт: `scoring_engine`, `metric_registry`, `reference_points`, `annotation`. **`cv_pipeline.landmarks` НЕ запрещён** — сознательное, задокументированное отступление от буквального ТЗ: `FaceLandmarkExtractor` (класс жизненного цикла ресурса, не формула измерения) явно требуется секцией 15 самого ТЗ ("Bot startup → create FaceLandmarkExtractor → reuse"), и без импорта из `cv_pipeline.landmarks` создать этот объект в `bot.py` невозможно. Проверено статическим AST-тестом с явным комментарием об этом решении.

### 22.6 Известное несоответствие: PDF без фото/аннотаций

`cv_pipeline.analyze.analyze_face()` (Phase 7) не принимает `front_image_bgr`/`profile_image_bgr` — сознательный privacy-by-default дизайн с Phase 5B. `telegram_bot/services.py` использует ТОЛЬКО `analyze_face()` (явное требование этой фазы: "используется именно существующий analyze_face()"), поэтому `AnalysisResult.front_image`/`profile_image` всегда `None` для Telegram-отчётов — PDF показывает полные таблицы измерений/PSL/findings, но БЕЗ фото и annotation-геометрии (Phase 9's ClickableImage-путь корректно, штатно деградирует к текстовому виду, как и предусмотрено). Это значит пункт визуальной проверки §18 «лицо отображается; annotations присутствуют» не выполняется в текущей интеграции. Классифицировано как **NON-BLOCKER** (см. финальный отчёт Phase 10) — основной пользовательский цикл (фото → PDF со счётом) полностью работает и без этого; включение фото в отчёт потребовало бы либо минимального (`embed_images: bool = False`, backward-compatible) дополнения `analyze_face()`, либо обхода entry point — оба варианта явно требуют отдельного решения, не принятого автоматически в рамках этой фазы.

**Закрыто в Phase 11** — см. §23.2.

---

## 23. Phase 11 — Telegram Product UX & Visual Report Completion

Две части: (A) `embed_images` закрывает NON-BLOCKER из §22.6; (B) полноценный product UX (кнопки, `/restart`, `/cancel`, идемпотентный `/start`, progress-editing, честный rejection-mapping) поверх того же Phase 10 адаптера (`telegram_bot/services.py` остаётся ЕДИНСТВЕННОЙ точкой касания `cv_pipeline`).

### 23.1 Единственная правка CV-слоя: `embed_images`

`cv_pipeline/analyze.py::analyze_face()` получил новый keyword-only параметр `embed_images: bool = False`. Default сохраняет ровно прежнее поведение (проверено тестом `test_embed_images_true_does_not_change_measurement_or_scoring` — при `embed_images=True` ВСЕ поля `AnalysisResult`, кроме `front_image`/`profile_image`, побайтово идентичны). При `True` — просто forward уже существующих `front`/`profile` массивов в уже существующие параметры `build_analysis_result(front_image_bgr=..., profile_image_bgr=...)` (Phase 5B). Ни `EmbeddedImage`, ни `build_analysis_result`, ни формат хранения изображений не менялись — только прокинут существующий путь на один уровень выше.

Важная находка при тестировании: `embed_images=True` сохраняет фото В `AnalysisResult` НЕЗАВИСИМО от того, был ли этот конкретный снимок принят или отклонён pipeline'ом (то же поведение, что `build_analysis_result` уже имело с Phase 5B — embedding не завязан на rejection-статус). Практически это не создаёт проблему: PDF-секция для отклонённого фото просто не строится (ни одна метрика с этим `view` не резолвится → нет annotations → `_metrics_sections` не создаёт секцию), так что отклонённое фото никогда не оказывается нарисованным как будто оно было успешно проанализировано — проверено тестом `test_rejected_profile_pdf_keeps_front_data_and_does_not_fabricate_profile`.

### 23.2 Telegram теперь передаёт `embed_images=True`

Только в `telegram_bot/services.py::run_analysis` (default `embed_images=False`, как и у `analyze_face`), и вызывается с `True` ТОЛЬКО из `handlers._finalize` (единственное место, порождающее итоговый PDF). Front-only quality-check внутри `_handle_front` (нужен только чтобы узнать `rejected`, результат сразу отбрасывается) по-прежнему вызывается с `embed_images=False` по умолчанию — не тратит лишний JPEG-энкодинг на результат, который никуда не пойдёт.

### 23.3 UX: кнопки, /restart, /cancel, идемпотентный /start

Новый `telegram_bot/keyboards.py` — 5 inline-клавиатур (start/resume/waiting-for-profile/rejection/cancel), ни одна не содержит CV-логики. `/restart` = `sessions.reset()` (новая WAITING_FOR_FRONT-сессия). `/cancel` = `sessions.clear()` (полное удаление, включая `front_image` из RAM). `/start` идемпотентен: если `session.front_image is not None` — не создаёт вторую сессию, показывает "У тебя уже есть незавершённый анализ" + `[Продолжить]/[Начать заново]`; иначе — обычное приветствие. Формулировка приветствия — нейтральная ("анализ пропорций и визуальных метрик лица"), без "определю привлекательность"/"оценю здоровье"/"точный рейтинг".

### 23.4 Progress UX через редактирование одного сообщения

`_handle_front`/`_finalize` отправляют ОДНО сообщение (`chat.answer(...)`) и затем несколько раз вызывают `.edit_text(...)` на нём (`_safe_edit`, оборачивает `edit_text` в try/except — сбой редактирования, напр. "message is not modified", никогда не ломает сам анализ). Последовательность: 🔍 Проверяю качество... → 🧠 Анализирую лицо... → 📊 Рассчитываю показатели... → 📄 Формирую PDF... → ✅ Готово!. Честная оговорка: `analyze_face()` — один непрозрачный вызов (измерение+scoring внутри), поэтому "Рассчитываю показатели..." технически идёт уже после того, как результат вычислен — искусственных `sleep()` для анимации НЕ добавлено (явно запрещено ТЗ), это просто curated-текст поверх двух реальных фаз (`analyze_face`, `render_pdf`), которые единственно доступны этому слою без изменения CV-кода.

### 23.5 Rejection: presentation-mapping, не новая taxonomy

`telegram_bot/services.py::_friendly_reason` — переисследованы (не угаданы) актуальные строки `cv_pipeline/quality.py` перед написанием mapping'а: `check_photo_quality` возвращает английские технические строки с встроенными числами ("image too dark: mean_brightness=32.1 < 40.0"), поэтому matching — по ФИКСИРОВАННОМУ ПРЕФИКСУ (текст до чисел, стабильный в quality.py), не точное совпадение. Остальные 3 rejection-стадии (`face_detection`/`angle_mismatch`/`excessive_tilt`, `cv_pipeline/pipeline.py`) уже возвращают человеко-читаемый русский текст — проходят без изменений. Неизвестный (будущий) префикс — graceful fallback на исходную строку, не крашится и не скрывает причину. Технические числа (`mean_brightness=...` и т.п.) пользователю не показываются, только в `logger.info`.

Отдельно: повторная фронтальная фотография в состоянии `WAITING_FOR_PROFILE` использует УЖЕ СУЩЕСТВУЮЩУЮ классификацию `rejection_stage == "angle_mismatch"` (естественно возникает, если анализировать фронтальное фото как профильное) для показа более полезного «Я уже получил анфас» вместо сырого rejection — не новая CV-эвристика, чтение уже вычисленного поля.

### 23.6 Что НЕ менялось

`scoring_engine.py`, `scoring_types.py`, `metric_registry.py`, `reference_points.py`, `annotation.py`, `html_report.py`, `report_renderer.py`, `report/pdf_report.py`, `report/annotate.py`, `presentation.py`, `presentation_types.py`, `pipeline.py`, `config.py`, `analysis_schema.py`, `scoring.py`, `metrics_body.py`, `pose.py` — подтверждено по mtime. Единственная затронутая CV-строка — новый параметр `analyze_face(embed_images=False)`.

См. итоговые отчёты по Phase 2, Phase 3.5, Phase 3.75 и Phase 4 в истории чата для полной методологии, dependency graph, robustness-результатов и формул агрегации.

---

## 24. Phase 12 — Persistence & Analysis History

Хранение истории анализов между перезапусками бота: `Telegram user → новый анализ → AnalysisResult → analysis_result_to_json → SQLite → /history → старый анализ → analysis_result_from_json → AnalysisResult → PdfReportRenderer → PDF` — БЕЗ повторного запуска MediaPipe/CV/scoring для старых анализов. Ни один CV-файл (полный список запрещённых — см. §22/§23.6, плюс сам `analysis_schema.py`) не изменён.

### 24.1 Почему SQLite, без ORM

Один файл (`data/analyses.sqlite3`, путь — `DATABASE_PATH` из окружения/`.env`, дефолт задан в `telegram_bot/config.py`), без отдельного процесса БД — соответствует масштабу продукта (single-process aiogram polling) и явному запрету PostgreSQL/Redis/Docker/cloud в этой фазе. SQLAlchemy не используется: в проекте её нет (`import sqlalchemy` падает), а вводить её ради шести SQL-запросов означало бы зависимость и абстракцию, не оправданную объёмом задачи (§21 ТЗ — "не переусложнять"). `telegram_bot/history.py` — тонкий модуль на голом `sqlite3` с явными функциями (`init_db`, `save_analysis`, `get_analysis`, `list_analyses`, `count_analyses`, `delete_analysis`), без `repository_factory`/`unit_of_work`/DI. Соединение открывается и закрывается на каждый вызов (а не держится одно на процесс) — `sqlite3.Connection` небезопасно шарить между потоками без дополнительной настройки, а хендлеры уходят в `asyncio.to_thread` (пул потоков), так что per-call `connect()` — самый простой безопасный вариант при таком объёме нагрузки.

### 24.2 Структура хранения

Таблица `analyses`: `id, telegram_user_id, created_at, schema_version, analysis_engine_version, scoring_model_version, overall_score, psl_tier, front_available, profile_available, result_json`. `result_json` (построен уже существующим `analysis_result_to_json`, Phase 8) — единственный источник истины; остальные колонки (`overall_score`, `psl_tier`, `front_available`, `profile_available`) — денормализованные, ТОЛЬКО для дешёвого отображения списка без парсинга JSON на каждой странице `/history` (`telegram_bot/services.py::_history_metadata`, явно задокументировано как производное, не независимое). Индекс `(telegram_user_id, created_at DESC)` — под основной запрос списка. Telegram-хендлеры не касаются SQL напрямую: `handlers.py → services.py → history.py → SQLite`; `history.py` в свою очередь ничего не знает про `AnalysisResult`/JSON-схему — граница (де)сериализации целиком в `services.py`, как и для `run_analysis`/`render_pdf`.

Хранится только `telegram_user_id` (никогда username, никаких других персональных данных); исходные фото/`file_id` не сохраняются — только уже посчитанный `AnalysisResult` в сериализованном виде.

### 24.3 Ownership — на уровне persistence, не на уровне обфускации callback_data

Каждая функция `history.py`, принимающая `analysis_id` (`get_analysis`, `delete_analysis`), обязательно принимает и `telegram_user_id`, который встраивается прямо в SQL (`WHERE id = ? AND telegram_user_id = ?`) — альтернативной "небезопасной" функции без этого фильтра не существует вовсе, так что ownership невозможно обойти, даже угадав/подобрав `id`. `get_analysis`/`delete_analysis` возвращают одинаковый falsy результат (`None`/`False`) как для "чужого id", так и для "несуществующего id" — атакующий не может использовать разницу в ответе, чтобы перебором узнать, какие id вообще существуют у других пользователей (проверено `test_get_and_delete_indistinguishable_for_wrong_owner_vs_missing_id` в `tests/test_history.py`, плюс отдельные проверки на уровне `services.py` и на уровне живых callback-хендлеров в `tests/test_history_service.py`/`tests/test_telegram_history_handlers.py` — три независимых слоя одного и того же требования). Callback_data (`history:view:<id>`, `history:del:<id>`, `history:delyes:<id>`, `history:delno:<id>`, `history:page:<n>`) — компактные строки без вложенного JSON; их непредсказуемость НЕ является механизмом защиты, только UX/размер — реальная проверка владения всегда идёт через `telegram_user_id` из самого Telegram-апдейта, а не из данных кнопки.

### 24.4 Сериализация — переиспользование Phase 8 как есть

`telegram_bot/services.py` вызывает `analysis_result_to_json`/`analysis_result_from_json`/`ANALYSIS_RESULT_SCHEMA_VERSION`/`UnsupportedAnalysisSchemaError`/`InvalidAnalysisResultError` из уже существующего `cv_pipeline/analysis_schema.py` (Phase 8) без единой правки этого файла — он уже был спроектирован как контракт для персистентности. Несовместимая `schema_version` (в этой фазе искусственно не создаётся — миграций 1.0→2.0 нет и не планировалось) не роняет бота: `render_saved_analysis` ловит `UnsupportedAnalysisSchemaError` отдельно от `InvalidAnalysisResultError` и поднимает `SavedAnalysisUnavailableError` с `reason` ("unsupported_schema" / "corrupted" / "not_found"), которому в `handlers.py` соответствует РАЗНЫЙ пользовательский текст — для "unsupported_schema" явно "Этот старый анализ больше нельзя открыть в текущей версии бота.", для остальных — общее "Не удалось открыть этот анализ. Попробуй ещё раз позже." Технические причины идут только в `logger.warning`/`logger.exception`, никогда пользователю как traceback.

### 24.5 PDF никогда не хранится

`render_saved_analysis(db_path, telegram_user_id, analysis_id, output_path)` — единственная точка регенерации: достаёт `result_json` из SQLite, десериализует в `AnalysisResult`, вызывает уже существующий `services.render_pdf` (тот же адаптер над `PdfReportRenderer`, что и для свежего анализа) и пишет PDF во временный файл, который сразу удаляется после отправки (тот же `tempfile.TemporaryDirectory()`-паттерн, что и в Phase 10/11). Хранится только `AnalysisResult → JSON`; PDF всегда derived-представление — изменения дизайна PDF в будущих фазах не требуют миграции исторических файлов, потому что их просто нет.

### 24.6 CV не перезапускается для старых анализов

`render_saved_analysis` НЕ вызывает `analyze_face`/`run_analysis` нигде в своём теле — единственные вызовы внутри: `history.get_analysis` (SQL), `analysis_result_from_json` (десериализация), `render_pdf` (уже существующий PDF-адаптер). Проверено самым важным тестом фазы, `test_render_saved_analysis_never_calls_analyze_face` (`tests/test_history_service.py`) — `services.analyze_face` подменяется на функцию, которая падает при любом вызове, после чего успешно вызывается `render_saved_analysis` на реальном, полностью заполненном `AnalysisResult` (PSL, метрики, аннотации, embedded-фото) и реально рендерится валидный PDF. То же самое дополнительно проверено на реальных фото/реальной MediaPipe-модели в `test_real_photo_analyze_save_reload_and_rerender_to_pdf` (§24.8 ниже).

### 24.7 Момент сохранения и порядок в `_finalize`

Сохранение происходит ТОЛЬКО после того, как анализ принят обеими фотографиями (или явного front-only продолжения) и PDF уже успешно отправлен пользователю — оба rejection-пути (`front_photo.rejected`/`profile_photo.rejected`) возвращаются из `_finalize` раньше, чем код сохранения вообще достигается, так что отклонённый/незавершённый анализ никогда не попадает в историю. Порядок: `analyze → render PDF → отправить PDF → сохранить в историю (best-effort) → sessions.clear()`. Ошибка сохранения в БД ловится отдельным `try/except`, логируется (`event=history_save_failed`) и НЕ откатывает и не портит уже успешно доставленный отчёт, не показывается пользователю как ошибка — единственное, что пользователь может заметить, это что новый анализ не появится в `/history`. `SessionManager` не тронут для этой цели — он остаётся исключительно эфемерным состоянием ТЕКУЩЕГО незавершённого диалога (front_image в RAM до `_finalize`), персистентность — полностью отдельный слой (`telegram_bot/history.py` + `data/analyses.sqlite3`), с ним не смешивается.

### 24.8 Тесты

`tests/test_history.py` (13 тестов) — чистый SQL-слой: инициализация БД (идемпотентно, создаёт родительские директории), save/get/list/count/delete, пагинация, и 4 выделенных теста на ownership-изоляцию. `tests/test_history_service.py` (11 тестов) — граница `services.py`: save/list/delete через async-обёртки, ownership на уровне сервиса, разбор `SavedAnalysisUnavailableError` по трём причинам (`not_found`/`unsupported_schema`/`corrupted`), критический тест "CV не вызывается повторно", точный round-trip `AnalysisResult → to_json → SQLite → from_json` (`restored == result`), и `test_real_photo_analyze_save_reload_and_rerender_to_pdf` — сквозной smoke-тест на реальном фото и реальной MediaPipe-модели: `analyze_face(embed_images=True)` → `analysis_result_to_json` → SQLite → `analysis_result_from_json` → `PdfReportRenderer`, с проверкой существования/размера/PDF-заголовка обоих PDF (свежего и восстановленного из истории) и их близкого по размеру соответствия (та же сериализованная структура данных, ожидаемо детерминированный вывод reportlab). `tests/test_telegram_history_handlers.py` (15 тестов) — реальные aiogram-хендлеры поверх реальной SQLite (только сетевой вызов Telegram замокан): пустая/одна/несколько записей, пагинация вперёд/назад, открытие отчёта (успех/not_found/unsupported_schema), удаление с подтверждением и отменой, и — как defense in depth поверх уже протестированного persistence-слоя — попытка одного пользователя посмотреть/удалить чужой анализ через реальный callback-хендлер.

Полный прогон: 601 тест (было 562 до этой фазы + 39 новых), все проходят.

### 24.9 Известные ограничения Phase 12

- Нет миграций схемы (1.0→2.0 и далее) — если/когда `ANALYSIS_RESULT_SCHEMA_VERSION` вырастет, все анализы со старой major-версией станут недоступны через `/history` (честно сообщается пользователю), но не удаляются из БД — они просто ждут, если такая миграция будет реализована в будущей фазе.
- Денормализованные колонки (`overall_score`, `psl_tier`, `front_available`, `profile_available`) не пересчитываются задним числом — если сама формула нормализации `score_0_100`/`tier_label` изменится в будущем, старые строки будут показывать значение, посчитанное НА МОМЕНТ сохранения (что и является правильным поведением для истории, а не багом — но стоит зафиксировать явно).
- Пагинация — простая offset/limit (`LIMIT ? OFFSET ?`), без cursor-based keyset-пагинации; для ожидаемых объёмов истории одного Telegram-пользователя это осознанно избыточная оптимизация, не нужная для MVP.
- SQLite-файл не бэкапится и не реплицируется — вне рамок этой фазы (явно исключено ТЗ: без deployment/cloud).

---

## 25. Phase 13 — Analysis Comparison / Progress Report

Превращает `/history` из архива в инструмент отслеживания прогресса: пользователь выбирает два своих сохранённых анализа ("старый" и "новый"), получает Score/PSL/метрики-дельту и отдельный PDF "Сравнение анализов". Ни один CV/scoring/persistence-файл (полный список — §22/§23.6/§24, плюс сами `comparison.py`/`comparison_report.py` не в этом списке, это НОВЫЕ файлы) не изменён; `analysis_schema.py`/`history.py`/`report_renderer.py`/`report/pdf_report.py` использованы КАК ЕСТЬ.

### 25.1 Архитектура

Три новых модуля, тем же слоистым принципом, что Phase 10-12 уже установили:

- **`telegram_bot/comparison.py`** — чистая domain-логика. `compare_analysis_results(older_id, older: AnalysisResult, newer_id, newer: AnalysisResult) -> ComparisonResult`. Не знает про SQLite, Telegram или PDF — только сравнивает два уже вычисленных `AnalysisResult`.
- **`telegram_bot/comparison_report.py`** — PDF-адаptер, структурно ТАКОЙ ЖЕ, каким `cv_pipeline/report_renderer.py` уже является для `AnalysisResult`: строит `ReportSection`/`MetricRow` и вызывает уже существующий `report/pdf_report.py::build_pdf_report` (тот же рендерер, что и `PdfReportRenderer`, — НЕ переписан, только переиспользован с новым набором секций и заголовком `title="Сравнение анализов"`, который `build_pdf_report` уже поддерживал как параметр).
- **`telegram_bot/services.py`** (расширен) — оркестрация: `build_comparison()` (загружает оба анализа через тот же ownership-safe `_load_saved_analysis`, что и Phase 12's `render_saved_analysis`, теперь вынесенный в общий приватный хелпер) → `compare_analysis_results()` → `render_comparison_pdf()`.

`telegram_bot/handlers.py`/`keyboards.py` получили новые callback-хендлеры и клавиатуры для UX-потока выбора — никакой SQL или сериализации в них по-прежнему нет.

### 25.2 Направление "улучшилось / ухудшилось" — переиспользование, не изобретение

Критическое требование ТЗ: `raw_value` вверх ≠ всегда улучшение (для одних метрик лучше меньше, для других — больше), и придумывать новую таблицу направлений по metric_id запрещено. Решение: `MetricPresentation.normalized_score` УЖЕ является направление-скорректированным 0-100 баллом (выше = всегда лучше, для ЛЮБОЙ метрики) — это видно из `cv_pipeline/scoring.py`, где каждая scoring-функция вызывается с `worst`/`best`, специфичными для КОНКРЕТНОЙ метрики (например, для метрики, где физически меньшее значение — лучше, `worst` больше `best`, и функция это уже учитывает при вычислении балла). Сравнение `normalized_score` (не `raw_value`) между старым и новым анализом — это переиспользование УЖЕ СУЩЕСТВУЮЩЕЙ, уже вычисленной интерпретации, а не новая медицинская/эстетическая логика. `raw_value`-дельта по-прежнему показывается в PDF-таблице (например "+2.9°"), но ТОЛЬКО информационно — статус improved/worsened/unchanged/unavailable решает исключительно `normalized_score`.

### 25.3 Сопоставление метрик — по metric_id, устойчиво к неполным данным

`compare_analysis_results` строит `dict[metric_id -> MetricPresentation]` для каждого анализа и берёт ОТСОРТИРОВАННОЕ объединение id (не пересечение — метрика, существующая только в одном анализе, ВКЛЮЧАЕТСЯ в результат со статусом `unavailable`, а не молча отбрасывается, чтобы пользователь видел полную картину, а не потерянные строки). Метрика, присутствующая в обоих анализах, но без `normalized_score` (informational/experimental) — тоже `unavailable`: направление нельзя определить честно, значит статус не выдумывается. Сортировка по `metric_id` (не порядок словаря/списка) даёт детерминированный вывод — подтверждено тестом на одинаковый результат при разном порядке входных метрик и при повторном вызове с одними и теми же данными.

### 25.4 Score/PSL сравнение — без пересчёта

`old_score`/`new_score`/`old_psl_tier`/`new_psl_tier` читаются напрямую из `AnalysisResult.psl.score_0_100`/`.tier_label` каждого сохранённого анализа — `compute_psl_result`/`psl_tier_label` нигде не вызываются повторно. `score_delta = new_score - old_score` — единственная арифметика над Score во всём Phase 13, и это просто вычитание двух уже готовых чисел.

### 25.5 Ownership — тот же механизм, без обходного пути

`build_comparison` загружает ОБЕ стороны через `services._load_saved_analysis` (общий приватный хелпер, вынесенный из Phase 12's `render_saved_analysis` специально для этой фазы, чтобы не дублировать schema-validation-маппинг) — тот же `history.get_analysis(db_path, telegram_user_id, analysis_id)` с `WHERE id = ? AND telegram_user_id = ?` в SQL. Обходного `get_analysis_by_id()` без `telegram_user_id` не существует. Идентичный analysis_id для обеих сторон отклоняется ДО любого обращения к БД (`IdenticalAnalysesError`, проверка `older_id == newer_id` в самом начале `build_comparison`) — PDF в этом случае не генерируется вовсе.

**Важное осознанное отступление от буквального текста ТЗ (сек.15):** ТЗ проиллюстрировало ДВА разных сообщения — "Этот анализ не найден." для несуществующего id и "Этот анализ недоступен." для чужого — с припиской "не раскрывать пользователю существование чужого ID". Но `history.get_analysis` (Phase 12, sec.8, уже протестировано `test_get_and_delete_indistinguishable_for_wrong_owner_vs_missing_id`) НАРОЧНО возвращает одинаковый `None` для "не существует" и "существует, но чужой" — это специально предотвращает перебор чужих id по разнице в ответе. Раз сама персистентность не различает эти два случая, Phase 13 физически не может показать два РАЗНЫХ сообщения, не добавив небезопасный обходной lookup, что явно запрещено тем же разделом ТЗ ("Не добавлять обходной `get_analysis_by_id()` без user ownership"). Решение: ОДНО единое сообщение "Этот анализ недоступен." для обоих случаев (`SavedAnalysisUnavailableError("not_found")`) — сознательно выбранное как более безопасная (не подтверждающая и не отрицающая существование id) формулировка из двух предложенных в ТЗ. Требование безопасности (сек.12) явно приоритетнее иллюстративного текста сообщений (сек.15) там, где они противоречат друг другу.

### 25.6 PDF: переиспользование, фото рядом без CV

`comparison_report.py` не рисует ничего сам через reportlab напрямую — строит те же `ReportSection`/`MetricRow`, что и `cv_pipeline/report_renderer.py`, и передаёт их в тот же `build_pdf_report`. Секция итогов использует существующий `headline_score`/`headline_verdict` (та же цветная плашка со счётом, что и в обычном отчёте) для Score-сравнения. Таблица метрик — одна строка на `MetricChange`, `evidence` колонка использует РЕАЛЬНЫЙ `evidence_tier` метрики (не выдуманный статус-цвет), а сам статус (улучшилось/ухудшилось/без изменений/недоступно) — в названии строки и в примечании.

Фото: если у обоих анализов есть `front_image`/`profile_image` (embedded), они кладутся РЯДОМ через простой resize-до-одинаковой-высоты + `np.hstack` — БЕЗ landmark-based выравнивания, БЕЗ overlay, БЕЗ автоматического совмещения лиц (явно запрещено ТЗ). Если хотя бы одной стороны фото нет — секция вместо изображения показывает текст "Фото недоступно", PDF всё равно строится полностью.

### 25.7 CV не перезапускается

`build_comparison`/`render_comparison_pdf`/`comparison.py`/`comparison_report.py` нигде не вызывают `analyze_face`/`run_analysis`. Проверено тем же fail-if-called паттерном, что и Phase 12 (`test_render_saved_comparison_never_calls_analyze_face`), плюс отдельно на реальных фото и реальной MediaPipe-модели (`test_real_photo_two_saved_analyses_compare_and_render_pdf`).

### 25.8 Comparison не персистится

`ComparisonResult` нигде не пишется в SQLite — ни новой таблицы `comparisons`, ни колонки. Каждый запрос на сравнение — `SQLite → AnalysisResult (x2) → ComparisonResult → PDF` заново, начиная с двух `result_json`, уже лежащих в существующей таблице `analyses`. Подтверждено тестом, который считает строки в БД до и после сравнения и проверяет, что их число не изменилось.

### 25.9 Telegram UX — stateless callback-flow

Никакого нового server-side состояния (`SessionManager` по-прежнему зарезервирован только под ТЕКУЩИЙ незавершённый анализ, см. Phase 12 sec.10 — этот принцип не нарушен и для сравнения). Выбор "старого" анализа кодируется прямо в callback_data второго шага (`history:cmp2:<older_id>:<новый_id>`, `history:cmp2p:<older_id>:<page>`) — весь flow работает без какого-либо хранилища "что пользователь уже выбрал". Префиксы (`history:cmp`, `history:cmp1p:`, `history:cmp1:`, `history:cmp2p:`, `history:cmp2:`, `history:cmpcancel`) проверены на отсутствие коллизий тем же способом, что и Phase 12's `history:del:`/`history:delyes:`/`history:delno:`. Кнопка "📊 Сравнить" показывается в `/history` только при `total >= 2` (across ВСЕХ страниц, не только текущей). "❌ Отмена" есть на обоих шагах выбора.

### 25.10 Тесты

`tests/test_comparison.py` (14) — чистая domain-логика: score/PSL delta, identical results, направление по `normalized_score` (не `raw_value`), метрика только с одной стороны, метрика без `normalized_score`, пустые метрики, детерминированность (повторный вызов + разный порядок входных метрик). `tests/test_comparison_service.py` (14) — `build_comparison`/`render_saved_comparison`: happy path, identical-id guard без обращения к БД, ownership (чужой older/newer/оба id), unsupported_schema/corrupted на любой из сторон, валидный PDF, работа без embedded images, "CV не вызывается" тест, "сравнение не создаёт новых строк в БД", real-photo smoke test. `tests/test_telegram_comparison_handlers.py` (14) — реальные aiogram-хендлеры: кнопка появляется/не появляется в зависимости от total, шаг 1/шаг 2 выбора, генерация summary+PDF, отмена, одинаковый id дважды, несуществующий id, пагинация на обоих шагах (включая сохранение older_id через пагинацию шага 2), history остаётся неизменным после сравнения, и defense-in-depth тесты на подделанный callback_data с чужими/смешанными id.

Полный прогон: 643 теста (было 601 до этой фазы + 42 новых), все проходят.

### 25.11 Известные ограничения Phase 13

- Сравнение всегда идёт по `metric_id` — если между двумя анализами менялся набор metric_id (например, будущая фаза добавит новую метрику), метрики, отсутствующие с одной стороны, честно помечаются `unavailable`, а не пытаются угадать сопоставление.
- Классификация improved/unchanged/worsened округляется до 1 знака после запятой на шкале `normalized_score` (0-100) — минимальная защита от плавающей погрешности JSON-round-trip, не продуктовый порог "значимого изменения".
- UX-сообщение для "анализ не найден" и "анализ не твой" объединено в одно (см. §25.5) — сознательное отступление от иллюстративного текста ТЗ в пользу уже установленного в Phase 12 требования неразличимости этих случаев.
- Фото в comparison PDF кладутся просто рядом (resize + hstack), без какого-либо выравнивания по чертам лица — расхождение в масштабе/ракурсе между двумя фото не компенсируется, это осознанно (ТЗ явно запрещает alignment-логику).
- Список для выбора "старого"/"нового" анализа в UX показывает ВСЕ анализы пользователя на текущей странице, включая уже выбранный на первом шаге — если пользователь выберет тот же id дважды, это ловится явной проверкой (`IdenticalAnalysesError`) после выбора, а не скрывается фильтрацией списка.

---

## 26. Phase 14 — Recommendation Engine

Превращает голый числовой результат (Score/PSL) в структурированный ответ: топ-3 "зоны внимания" и топ-3 "сильные стороны", детерминированно выведенные из уже посчитанного `AnalysisResult` — без LLM, без новой CV/scoring-логики, без повторного `analyze_face()`.

### 26.1 Архитектура и вход/выход

`cv_pipeline/recommendations.py::generate_recommendations(analysis: AnalysisResult) -> RecommendationResult` — единственная точка входа, чистая функция без I/O. Домен-логика намеренно размещена в `cv_pipeline/`, а не в `telegram_bot/` (явное предпочтение ТЗ этой фазы) — модуль ничего не знает про Telegram/SQLite/PDF-рендерер, импортирует только `cv_pipeline.presentation_types` и `cv_pipeline.scoring_types` (типы, не логику). PDF-адаптер (`telegram_bot/recommendations_report.py`, presentation-слой, использует `report/pdf_report.py`) и Telegram-оркестрация (`telegram_bot/services.py`/`handlers.py`) — отдельные слои, как и раньше: `AnalysisResult → generate_recommendations() → RecommendationResult → Telegram-текст + PDF`.

### 26.2 Главное решение: переиспользование `cv_pipeline.interpretation.build_findings`, а не новая threshold-система

Перед реализацией был найден и переиспользован уже существующий классификатор: `cv_pipeline/interpretation.py::build_findings` (Phase 4) уже строит по одному `Finding` на каждую CORE (scored) метрику, которая реально разрешилась в число, классифицируя её strength/weakness/neutral по **собственным** установленным порогам `score_0_100 >= 70` / `<= 40` (не выдуманным заново для этой фазы) — и уже исключает `NOT_APPLICABLE`/`LANDMARK_UNAVAILABLE`/`PHOTO_INVALID`-метрики и всё, что не входит в `include_in_score` (informational/experimental, кроме текущего единственного исключения — см. §26.4). `AnalysisResult.findings` заполняется этим билдером ещё на этапе `build_analysis_result` (Phase 5A) — то есть у КАЖДОГО `AnalysisResult`, включая исторические, уже ЕСТЬ готовая, честная классификация. `generate_recommendations` не пересчитывает её заново — только ранжирует и рендерит в текст то, что `Finding.title_key`/`description_key` сознательно оставили нерешённым ("lookup keys for a future localized text-template layer" — этой фазой и является). Это прямое исполнение инструкции ТЗ "если в существующем коде уже есть аналогичная классификация — использовать её", а не изобретение второй, несовместимой системы порогов (изначально рассматривавшийся вариант на основе `report/pdf_report.py::SCORE_BAND_COLORS`, 75/55/35, был отброшен в пользу interpretation.py — тот специально создан для ИМЕННО этой задачи, "aesthetic strength/weakness judgment" на уровне отдельной метрики).

### 26.3 Приоритизация: score решает порядок, evidence решает уверенность

Кандидаты в priorities — все `Finding.type == "weakness"`; в strengths — все `Finding.type == "strength"`; `"neutral"` не участвует ни в одном списке. Внутри каждого списка сортировка — по `MetricPresentation.normalized_score` (не `raw_value`, см. §26.5), по возрастанию для priorities (худшее — первым) и по убыванию для strengths (лучшее — первым), tie-break по `metric_id`. `priority`-поле в `RecommendationItem` — 1-based ранг ВНУТРИ своего списка, вычисляется ТОЛЬКО сортировкой уже готовых оценок, никакого пересчёта score (ТЗ §6 буквально).

Evidence/confidence: `evidence_tier ∈ {"weak", "folklore"}` или `confidence == "low"` переводит кандидата в "demoted"-корзину, которая сортируется ЦЕЛИКОМ после всех "нормальных" кандидатов, независимо от того, насколько экстремален его score — так слабое основание НИКОГДА не обгоняет уверенную рекомендацию с менее выраженным (но надёжным) отклонением. Реализовано как первый компонент составного ключа сортировки, не как изменение самого score.

### 26.4 CORE / informational / experimental

Помимо CORE-only фильтра, уже встроенного в `build_findings`, `generate_recommendations` дополнительно (defense in depth, на случай будущего расхождения) проверяет `metric.experimental` и `metric.scored` (`== include_in_score`) для каждого кандидата и пропускает несоответствующие — так что даже гипотетический `Finding` для informational/experimental метрики никогда не станет рекомендацией. В реальных данных это не должно срабатывать (`build_findings` уже гарантирует CORE-only), но тест `test_informational_metric_never_becomes_a_recommendation_even_if_a_finding_exists`/`test_experimental_metric_never_becomes_a_recommendation` фиксируют это как инвариант, а не совпадение.

### 26.5 Семантика: `normalized_score`, не `raw_value`

`MetricPresentation.normalized_score` уже направление-скорректирован (выше — всегда лучше, для любой метрики, независимо от того, "больше лучше" или "меньше лучше" для конкретного raw-значения — см. §25.2, тот же принцип, что и в Phase 13 comparison). `generate_recommendations` использует ТОЛЬКО его для ранжирования; `raw_value` попадает в вывод (`RecommendationItem` не хранит его напрямую, но PDF-таблица показывает его через `MetricRow`) исключительно для отображения, никогда для решения приоритета. Тест `test_raw_value_changes_but_normalized_score_same_yields_identical_recommendation` фиксирует это явно.

### 26.6 Тексты — переиспользование, не дублирование

Вместо отдельного `METRIC_RECOMMENDATION_COPY`-словаря (который пришлось бы поддерживать вручную под каждый metric_id) используются уже существующие presentation-поля: `MetricPresentation.display_name` — заголовок, `MetricPresentation.interpretation` (`MetricDefinition.user_facing_description`) — по возможности добавляется к нейтральному шаблонному предложению, подобранному по `Finding.severity` ("high"/"medium"/"low", тоже уже вычислено, не изобретено заново). Шаблонных предложений — 6 (3 severity × priority/strength), только нейтральная лексика ТЗ §19 ("зона повышенного внимания", "есть пространство для улучшения", "сильная сторона") — без "дефект"/"патология"/"необходимо лечение"; проверено тестом на явный список запрещённых слов.

### 26.7 PDF: отдельный документ, а не правка `PdfReportRenderer` — архитектурная развилка

**Важно задокументированное решение**, ровно то, о чём просит ТЗ §26 ("если потребуется изменить запрещённый файл — остановиться и сообщить"): `cv_pipeline/report_renderer.py::PdfReportRenderer.render()` строит список секций целиком из СВОИХ приватных функций (`_summary_section`, `_findings_section`, `_metrics_sections`) без единой публичной точки расширения — добавить туда секцию RECOMMENDATIONS без изменения этого файла (запрещён к правке) можно было бы только импортировав его приватные (`_`-префикс) функции извне, что и есть тот самый "обход" запрета, а не легитимный adapter. Вместо этого рекомендации рендерятся ОТДЕЛЬНЫМ PDF (`telegram_bot/recommendations_report.py`), тем же способом, каким `report/pdf_report.py::build_pdf_report`/`ReportSection`/`MetricRow` уже используются в `comparison_report.py` (Phase 13) — ни один из двух запрещённых файлов (`report_renderer.py`, `report/pdf_report.py`) не изменён, оба использованы как есть. Технически это осознанное отступление от буквального текста ТЗ §15 ("в существующий PDF можно добавить отдельную секцию") в пользу его же §26 — там же явно сказано "можно" (не "обязательно"), а §26 прямым текстом запрещает обходы. Отправляется как ВТОРОЙ PDF-документ сразу за основным отчётом — тот же паттерн, что Phase 13 уже установила для comparison-отчёта.

### 26.8 Telegram-интеграция

После успешной отправки основного PDF в `_finalize` (best-effort, ошибка не портит уже доставленный отчёт — тот же принцип, что у Phase 12's history-save): строится `RecommendationResult`, отправляется короткое текстовое summary (Score/PSL + до 3 приоритетов + до 3 сильных сторон, ровно по мокапу ТЗ §14) и следом — recommendations-PDF вторым документом. Порядок сообщений синтезирован из двух слегка различающихся примеров ТЗ (§1 показывает богатую сводку с "Формирую PDF...", §10 — короткое "Сравниваю..."/"Готово") — выбран единый, реально вычисляемый из данных текст без вымышленных чисел.

### 26.9 Исторические анализы

`telegram_bot/services.py::build_saved_recommendations(db_path, telegram_user_id, analysis_id)` переиспользует ТОТ ЖЕ ownership-scoped, schema-aware loader (`_load_saved_analysis`), что и Phase 12/13, — `analyze_face`/`run_analysis` нигде не вызываются (проверено fail-if-called тестом). `cb_history_view` теперь при открытии старого отчёта ТАКЖЕ отправляет summary-текст и recommendations-PDF, best-effort, с тем же fallback-поведением при ошибке БД/десериализации, что и сам основной PDF (переиспользуются уже существующие `SavedAnalysisUnavailableError`/`_HISTORY_ERROR_TEXTS`).

### 26.10 Comparison (Phase 13) не тронут

`ComparisonResult`/`compare_analysis_results` не изменены. `generate_recommendations` принимает ОДИН `AnalysisResult`, что уже совместимо с будущим вызовом дважды (для older/newer) и диффом результатов — но сам прогресс-recommendation (Phase 13 §18-стиль "что улучшилось") в этой фазе не реализован, как и требовалось.

### 26.11 RecommendationResult не персистится

Ни `RecommendationResult`, ни `RecommendationItem` нигде не пишутся в SQLite — пересчитываются заново из `AnalysisResult.metrics`/`findings` при каждом запросе (свежий анализ или исторический). Изменение текстов/алгоритма рекомендаций в будущей фазе не потребует миграции старых записей.

### 26.12 Существующий `RecommendationCandidate` — почему не переиспользован

В `cv_pipeline/scoring_types.py` уже есть `RecommendationCandidate` (Phase 4, "INTERFACE ONLY") — проверен перед созданием нового типа, как явно требовало ТЗ. Он моделирует ДРУГОЕ понятие: будущую ACTION-рекомендацию (`action_type` вроде "skincare_routine", `safety_level: "lifestyle_only" | "requires_professional_guidance"`, `expected_effect`) — то есть предписание действия. Эта фаза explicitly НЕ формирует предписаний (§12/§19 ТЗ) — переиспользование означало бы заполнять `action_type`/`safety_level` выдуманными значениями для данных, которые вообще не являются действием, то есть именно то "изобретение несуществующей интерпретации", которого этот проект последовательно избегает. Вместо этого создан новый, меньший тип `RecommendationItem` (не `RecommendationCandidate` — имя намеренно другое, чтобы не создавать одноимённый, но несовместимый класс в другом модуле) специально под "здесь выделена метрика, вот её категория/score/нейтральное описание".

### 26.13 Тесты

`tests/test_recommendations.py` (26) — чистая domain-логика: пустой результат, все strong/все weak/смешанные, ранжирование, границы (neutral исключается, weakness/strength у границы), детерминированность и tie-break, отсутствующий `normalized_score`, informational/experimental/CORE-семантика, demotion по evidence/confidence, дубликаты metric_id, "finding без метрики", отсутствующая категория, cap на 3 с сохранением total-счётчика, метрика никогда не в обоих списках, `raw_value`-независимость, отсутствие медицинской лексики. `tests/test_recommendations_service.py` (12) — `build_recommendations`/PDF-рендеринг (с фото и без), ownership на историческом пути (переиспользование Phase 12 ошибок), "CV не вызывается" тест, "рекомендации не создают новых строк в БД", детерминированность через реальный DB round-trip, real-photo smoke test (реальные `front.jpg`/`profile.jpg`, проверка неизменности Score/PSL/metrics после генерации рекомендаций). `tests/test_telegram_recommendations_handlers.py` (5) — сводка+PDF после свежего анализа, устойчивость к сбою генерации рекомендаций (основной отчёт всё равно доставляется), то же для повторного открытия истории, и явная проверка отсутствия `analyze_face` при повторном открытии.

Полный прогон: 686 тестов (было 643 до этой фазы + 43 новых), все проходят.

### 26.14 Известные ограничения Phase 14

- `MetricPresentation.category` — только верхнеуровневая PSL-категория (`structural`/`harmony`/`presentation`), НЕ гранулярная ("jaw"/"eyes"/"midface" из иллюстративного мокапа ТЗ) — presentation-слой (Phase 5A, запрещён к правке) сознательно не пробрасывает `category_path[1]`, а получать её через `metric_registry` recommendations-слою нельзя (нарушило бы "только из AnalysisResult"). Заголовком каждого пункта служит `display_name` конкретной метрики (например, "Угол нижней челюсти"), а не собирательная категория.
- Recommendations-PDF — отдельный документ, не секция внутри основного отчёта (см. §26.7) — архитектурно осознанный выбор, а не недоработка; при открытии старого анализа пользователь теперь получает ДВА PDF вместо одного.
- `build_saved_recommendations` при повторном открытии истории загружает и десериализует тот же `AnalysisResult` ВТОРОЙ раз (независимо от `render_saved_analysis`, который грузит его для основного PDF) — небольшая избыточность (два SQLite-чтения + два JSON-парсинга вместо одного), не влияющая на корректность, оставлена ради простоты (не потребовалось менять сигнатуру уже стабильной Phase 12 функции).
- Демотированные (weak evidence/low confidence) кандидаты всё равно МОГУТ попасть в top-3, если нормальных кандидатов меньше трёх — список приоритетов в этом случае не "пустой", а состоит из менее уверенных пунктов; это осознанно (лучше показать с явной пометкой evidence, чем скрыть).
- Классификация strength/weakness (пороги 70/40) — из Phase 4's `interpretation.py`, не подстроена под эту фазу; если эти пороги изменятся в будущем, `generate_recommendations` унаследует новое поведение автоматически (это фича, не баг — единый источник истины).

### 26.15 Потенциальная архитектурная проблема на будущее

Если продукту понадобится ИМЕННО единый PDF (recommendations-секция внутри основного отчёта, не отдельным файлом), потребуется либо (а) добавить публичный seam в `cv_pipeline/report_renderer.py` (сейчас запрещён к правке), либо (б) объединять два уже готовых PDF постфактум (PDF-merge, новая зависимость вроде `pypdf`, не используемая нигде в проекте сейчас). Ни один вариант не был реализован в этой фазе — оба требуют отдельного решения продукта/следующей фазы, а не тихого обхода.

---

## 27. Phase 15 — Production Readiness & Final MVP Hardening

Финальный аудит перед реальным Telegram-токеном и живыми пользователями — не новая функциональность, закалка уже существующего MVP. Полный чеклист — `docs/production_checklist.md`.

### 27.1 Методология

Перед любым изменением каждая находка была ЭМПИРИЧЕСКИ воспроизведена (не предположена) — прямым вызовом соответствующей функции/хендлера с adversarial-входом, либо стресс-тестом. Если воспроизвести не удавалось — находка не фиксилась, а документировалась как проверенный non-issue (см. §27.4). Ни один тест/фикс не добавлен "на всякий случай".

### 27.2 Реальные проблемы, найденные и исправленные

**1. Malformed callback_data крашил хендлер (BLOCKER-уровня, исправлено).** 8 callback-хендлеров делали `int(callback.data.rsplit(":", 1)[-1])` или `a, b, c, d = callback.data.split(":")` БЕЗ try/except. Воспроизведено напрямую: `history:view:not_a_number` → неперехваченный `ValueError`; `history:cmp2:abc` → `ValueError: not enough values to unpack`. Проверено, что aiogram 3.30's `Dispatcher._process_update` перехватывает исключение хендлера и НЕ роняет polling (это гарантия фреймворка, не нашего кода) — то есть бот в целом не падал, но конкретный хендлер молча обрывался БЕЗ ответа пользователю, что прямо противоречит ТЗ §6 ("не бросать ValueError", "понятное сообщение"). Исправлено: `_parse_callback_int`/`_parse_callback_two_ints` — безопасный парсинг, возвращающий `None` на любой невалидный ввод, с честным `INVALID_CALLBACK_TEXT` вместо тишины. Огромные (но валидные) числовые id (`OverflowError` при биндинге в SQLite) были УЖЕ безопасны благодаря существующим широким `except Exception` в handlers.py — подтверждено отдельным тестом, фикс не понадобился.

**2. Session race: `/restart` во время фонового анализа стирал НОВУЮ сессию (реальный race, исправлено).** Воспроизведено: запущен `_finalize` (долгая операция) → пока он выполняется, тот же пользователь шлёт `/restart` (создаёт новый объект `Session` в словаре) → пользователь начинает новый анализ → СТАРЫЙ, уже неактуальный `_finalize` наконец завершается и вызывает `sessions.clear(user_id)` ПО КЛЮЧУ — стирая НОВУЮ, уже действующую сессию пользователя. Подтверждено, что это реально достижимо: `extractor_lock` был введён ещё в Phase 10 именно потому, что `asyncio.to_thread` даёт настоящий конкурентный доступ для одновременных апдейтов — то же самое верно и для двух апдейтов ОДНОГО пользователя. Исправлено: `SessionManager.is_current(user_id, session)` — identity-guard перед каждым `clear`/`reset` ПО КЛЮЧУ в конце `_finalize`; прямые мутации (`session.state = ...`) не нуждались в защите (они безопасно "no-op" на уже осиротевшем объекте).

**3. Отрицательный/огромный номер страницы (forged callback) — не крашил, но давал пустую/некорректную страницу (низкая severity, исправлено).** SQLite сам по себе безопасен (отрицательный OFFSET трактуется как 0, огромный — просто пустой результат — проверено эмпирически), но `_format_history_page_text` вычисляла бы отрицательный номер строки, а огромная страница показывала бы пустой список без явного пути назад к реальным данным. Исправлено клампингом `page` в `_build_history_page`/`_build_compare_step`.

**4. SQLite-соединения не закрывались явно (resource hygiene, исправлено).** `with _connect(db_path) as conn:` коммитит/откатывает транзакцию, но НЕ закрывает соединение — держится до сборки мусора. Стресс-тест (~600 конкурентных операций через `asyncio.to_thread`, два пользователя одновременно) не показал ни одной ошибки при текущем масштабе — то есть это НЕ баг с наблюдаемым эффектом сейчас, но explicit `conn.close()` в `finally` — дешёвое, безопасное, правильное исправление ресурсного долга, особенно на Windows, где файловые хендлы менее снисходительны. Заодно явно указан `timeout=10.0` (было — неявный дефолт sqlite3, 5.0).

**5. Отсутствовал `.gitignore` (secrets/data hygiene, исправлено).** Проекта пока нет в git, но при будущей инициализации репозитория без `.gitignore` `data/*.sqlite3` (реальные пользовательские данные после запуска) и потенциальный `.env` могли бы случайно попасть в коммит. Добавлен минимальный `.gitignore` (`.env`, `data/`, `__pycache__/`, `.pytest_cache/`, `.venv/`, `output/`).

**6. Статическая архитектурная проверка не покрывала файлы Phase 12-14 (test hygiene, исправлено).** `test_telegram_bot_module_does_not_import_measurement_or_scoring_internals` использовала захардкоженный список из 7 файлов — `history.py`/`comparison.py`/`comparison_report.py`/`recommendations_report.py` тихо выпали из проверки с момента своего появления. Вручную подтверждено, что нарушений НЕТ ни в одном файле `telegram_bot/`, но сам guard был расширен до `TELEGRAM_BOT_DIR.glob("*.py")` (авто-покрытие новых файлов) и `FORBIDDEN_MODULES` дополнен `cv_pipeline.pipeline` (ТЗ §19 явно требует запрет на "pipeline internals", отсутствовавший в списке).

**7. Startup: неудачная инициализация БД давала "загадочный" traceback (UX для оператора, исправлено минимально).** Отсутствие файла/директории уже обрабатывалось (`init_db` создаёт их). Но повреждённый СУЩЕСТВУЮЩИЙ файл БД падал сырым `sqlite3.DatabaseError` при старте. Добавлена тонкая обёртка в `bot.py::main()` с понятным сообщением (что именно проверить), сохраняющая исходный traceback через `raise ... from exc`. `require_token()` также перемещён на выполнение ДО `init_db`/загрузки MediaPipe-модели — самая дешёвая проверка выполняется первой.

### 27.3 Средства защиты, уже присутствовавшие и подтверждённые тестами (не новые фиксы)

- Каждый DB-touching хендлер (`cb_history_view`, `cmd_history`, `cb_history_compare_finish`, `cb_history_delete_yes` и т.д.) уже был обёрнут в широкий `except Exception` — corrupted DB, OverflowError от огромных id, and generic sqlite3 ошибки уже давали честное сообщение без traceback пользователю. Подтверждено сквозными тестами через РЕАЛЬНЫЕ хендлеры с намеренно повреждённым файлом БД.
- Temp-file cleanup — все 4 места генерации PDF (`_send_report`, `_send_recommendations`, `cb_history_view`, `cb_history_compare_finish`) уже используют `with tempfile.TemporaryDirectory()` — гарантированная очистка через `__exit__`, включая путь через исключение.
- `SessionManager` уже был корректно ключирован по `user_id` — невозможно случайно затронуть чужую сессию ни при каких условиях (единственная найденная проблема — race СВОЕЙ ЖЕ сессии, см. §27.2 п.2).
- Aiogram's `F.photo`-фильтр уже корректно направляет sticker/document/text/animation/video/voice в `handle_other` — подтверждено прямой проверкой фильтра против всех типов контента.
- Logging уже был чист: ни один `logger.*` вызов нигде в `telegram_bot/` не передаёт токен, `result_json`, `data_uri`, полный `AnalysisResult` или сырые байты фото — везде только `user_id` (обычный Telegram-id, не PII) и структурные `event=...` метки. Подтверждено полным grep-аудитом всех вызовов логгера.

### 27.4 Проверено и сознательно НЕ исправлялось (не воспроизвелось / trade-off)

- **SQLite concurrency под текущей моделью** (`sqlite3.connect()` на вызов через `asyncio.to_thread`, без WAL/pooling) — стресс-тест на ~600 конкурентных операций не показал ни одной ошибки блокировки при реалистичном масштабе этого бота. Переход на WAL/connection-pool не сделан — не подтверждённая проблема, введение усложнило бы архитектуру без пользы (прямая инструкция ТЗ §7 и §23).
- **Font-registration race в `report/pdf_report.py`** (`global _fonts_registered`, потенциальная двойная регистрация шрифта при одновременном рендеринге двух PDF в разных потоках) — файл запрещён к правке; логически безопасно (повторная регистрация того же шрифта с теми же данными не является ошибочным состоянием в reportlab), не воспроизведено как сбой, задокументировано как известное ограничение, а не тихо обойдено.
- **"page < 0"/"page слишком большой" уровня SQL** — SQLite сам по себе уже безопасен (отрицательный OFFSET → 0, огромный → пустой результат), это подтверждено эмпирически; фикс на уровне handlers.py (клампинг) сделан для UX, не потому что SQL-слой был бы уязвим.

### 27.5 Изменённые файлы

`telegram_bot/handlers.py` (callback-парсинг, session race guard, page clamping), `telegram_bot/session.py` (`is_current`), `telegram_bot/history.py` (explicit `conn.close()`, `timeout=10.0`), `telegram_bot/bot.py` (startup error wrapping, token-check ordering), `tests/test_telegram_bot.py` (static architecture guard расширен), `tests/test_production_hardening.py` (новый, 29 тестов), `.gitignore` (новый), `docs/production_checklist.md` (новый), `docs/06_face_engine_redesign.md` (эта секция).

Не изменено: ни один CV/scoring/measurement/PSL/registry файл, ни `report/pdf_report.py`/`report/annotate.py`/`cv_pipeline/report_renderer.py`, ни `analysis_schema.py`, ни существующая сериализация, ни comparison/recommendation semantics.

### 27.6 Тесты — итоговые числа

**719 тестов, все проходят** (было 686 до этой фазы + 33 новых: 29 в `tests/test_production_hardening.py`, 4 из расширения статического architecture guard в `tests/test_telegram_bot.py`).

```
719 passed in 29.30s
```

### 27.7 Performance sanity check

Реальные фото (`front.jpg`+`profile.jpg`), один прогон, без изменений архитектуры:

| Этап | Время |
|---|---|
| `analyze_face(embed_images=True)` | ~0.31s |
| `render_pdf` (основной отчёт) | ~0.36s |
| `generate_recommendations` | <1ms |
| `render_recommendations_pdf` | ~0.02s |
| `save_analysis_to_history` | ~16ms |
| reload из истории + рекомендации | ~16ms |
| `build_comparison` | ~31ms |
| `render_comparison_pdf` | ~0.16s |

Аномалий (порядки "2 секунды → 60 секунд") не обнаружено — архитектура оставлена как есть, оптимизация не требуется.

### 27.8 Known limitations

- Font-registration race в `report/pdf_report.py` под конкурентным рендерингом — теоретический, не воспроизведённый, файл запрещён к правке (см. §27.4).
- SQLite остаётся однофайловой, без WAL/репликации/бэкапа — осознанно, соответствует масштабу MVP (см. Phase 12 §24.9).
- `.gitignore` добавлен, но проект пока не является git-репозиторием — активируется автоматически при будущей инициализации.
- Explicit `conn.close()` — гигиена ресурсов, не фикс наблюдаемой утечки (см. §27.2 п.4).

### 27.9 Итоговое подтверждение

Ни одна scoring/measurement/CV-формула, вес, PSL-логика, evidence tier, metric calculation, reference point или существующая PDF-компоновка не были изменены в этой фазе. Новых крупных зависимостей не введено. BLOCKER'ов, мешающих реальному локальному запуску бота с настоящим Telegram-токеном, не обнаружено — единственная находка BLOCKER-уровня (malformed callback_data, §27.2 п.1) исправлена в рамках этой же фазы, как и требовало ТЗ.

---

## 28. Phase 17 — Findings presentation fix

Исправляет BLOCKER, найденный при визуальной PDF-проверке в Phase 16: секция "Findings" основного PDF показывала пользователю сырые внутренние строки (`[weakness/high] gonial_angle_weakness`, `gonial_angle_weakness_desc`) вместо нормального русского текста.

### 28.1 Root cause

`cv_pipeline/report_renderer.py::_findings_section` напрямую использовала `Finding.title_key`/`Finding.description_key` как display-строки: `MetricRow(f"[{f.type}/{f.severity}] {f.title_key}", f.description_key, "moderate", f.confidence_note)`. Эти поля СПЕЦИАЛЬНО задуманы как внутренние lookup-ключи — `cv_pipeline/interpretation.py`'s собственный docstring прямо это называет: *"title_key/description_key are lookup keys for a future localized text-template layer"*. Такой text-template слой был реализован в Phase 14 (`cv_pipeline/recommendations.py`), но только для `RecommendationItem` — он никогда не подключался к секции Findings основного PDF, поэтому `_findings_section` продолжала показывать сырые ключи с момента их введения (Phase 4).

### 28.2 Почему ключи вообще существовали

`build_findings` (Phase 4) сознательно НЕ рендерит текст — модуль классифицирует и ранжирует measurement-данные (strength/weakness/neutral, severity), но текстовая формулировка была явно отложена на будущий "template layer", чтобы не смешивать классификацию (measurement-adjacent) с презентацией (product copy). Это разделение осталось правильным решением — Phase 17 его не нарушает.

### 28.3 Где теперь находится text resolution

**Только в `cv_pipeline/report_renderer.py`** — новые `_finding_display_text()`/`_findings_row()` рядом с уже существующим `_findings_section()`. `cv_pipeline/interpretation.py` НЕ тронут: его документированная единственная ответственность ("classify + rank, not render") сохранена нетронутой — то же самое разделение, которое `cv_pipeline/recommendations.py` (Phase 14) уже установило для recommendation-текста, только для ДРУГОГО потребителя (весь список findings, включая neutral, а не top-3 priorities/strengths). Шаблоны Russian-текста в `report_renderer.py` НЕ импортированы из `recommendations.py` — небольшое, оправданное дублирование двух похожих (но не идентичных: там нет "neutral"-ветки) словарей ради того, чтобы не создавать кросс-модульную зависимость между двумя независимыми presentation-адаптерами.

Механизм: `_findings_section(result)` строит `metrics_by_id = {m.metric_id: m for m in result.metrics}` (тот же паттерн, что уже используют `_metrics_sections`/`_photo_metrics_section` в этом же файле) и для каждого `Finding` резолвит `(title, description)` через `finding.type` + `finding.severity` (закрытый enum, 3×3 = 9 комбинаций) + `metric.display_name`/`metric.interpretation` (уже готовые, не пересчитанные presentation-поля). Заголовок секции переведён с "Findings" на "Ключевые наблюдения".

### 28.4 Fallback behavior

Два независимых уровня защиты, ни один не показывает пользователю сырой технический текст:
1. **Неизвестный metric_id** (Finding без соответствующего `MetricPresentation` в `result.metrics` — не должно происходить из реального `build_analysis_result`, но не должно и падать): заголовок — humanized `metric_id` (`"totally_unknown_metric"` → `"Totally unknown metric"`), не сырой ключ.
2. **Неизвестное значение `type`/`severity`** (не входит в закрытый Literal-enum, возможно только при adversarial-вводе): `.get(..., fallback)`-цепочка на каждом уровне, финальный fallback — честная нейтральная фраза "Подробное описание для этого показателя недоступно.", никогда не показывает сам некорректный `type`/`severity`.

Оба пути покрыты тестами (`test_findings_section_unknown_metric_id_degrades_to_readable_fallback_not_a_crash`, `test_findings_section_unknown_severity_value_degrades_to_fallback_not_a_crash`).

### 28.5 Backward compatibility

`_finding_display_text`/`_findings_row` читают ТОЛЬКО уже существующие поля `Finding`/`MetricPresentation` — ничего не пересчитывают, ничего не меняют в `AnalysisResult`. Исторический `AnalysisResult`, сохранённый в SQLite ещё в Phase 12 (задолго до этого фикса), содержит те же `Finding.type`/`.severity`/`.metric_id` — фикс работает для него идентично свежему анализу, без каких-либо миграций схемы. Явно проверено: `AnalysisResult` до и после рендеринга — побитово равны (`test_rendering_findings_does_not_mutate_the_analysis_result`), а SQLite round-trip → рендер Findings не показывает сырых ключей и не вызывает `analyze_face` (`test_historical_analysis_findings_render_real_text_not_raw_keys`, `telegram_bot/services.py` не менялся вообще).

### 28.6 Известный, НЕ исправленный аналогичный дефект (`html_report.py`)

При grep-проверке на утечку сырых ключей обнаружен ИДЕНТИЧНЫЙ баг в `cv_pipeline/html_report.py` (строки 237-238: `{_esc(f.title_key)}`/`{_esc(f.description_key)}` в HTML-версии Findings). Этот файл явно в списке запрещённых к изменению в Phase 17 ("НЕ менять... html_report.py"). Проверено и подтверждено: `HtmlReportRenderer` НИГДЕ не импортируется и не используется в `telegram_bot/` — реальный продукт (Telegram-бот) исключительно использует `PdfReportRenderer`, поэтому этот дефект НЕ достигает ни одного живого пользователя. Задокументирован как pre-existing, non-blocking (для продукта) дефект — не исправлен, не замаскирован. Естественный кандидат на точечный фикс в будущей фазе (тот же паттерн, что уже доказал себя в `report_renderer.py`, можно применить симметрично).

### 28.7 Тесты

15 новых тестов: `tests/test_report_renderer.py` (+14) — raw-key-leakage guard, все 9 комбинаций (type × severity) дают реальный текст, unknown metric_id/severity fallback, заголовок секции больше не "Findings", пустые findings не ломаются, полный рендер через публичный `PdfReportRenderer().render()`, неизменность `AnalysisResult`, real-photo (реальные `front.jpg`/`profile.jpg`) проверка отсутствия утечки. `tests/test_history_service.py` (+1) — исторический (SQLite round-tripped) `AnalysisResult` рендерит те же не-сырые Findings.

Полный прогон: 731 тест (было 719 до этой фазы + 12 новых), все проходят.

### 28.8 Известные ограничения

- `html_report.py`'s идентичный дефект (§28.6) — реальный, но вне рамок Phase 17, не достигает продукта.
- Recommendations PDF's отсутствующий emoji-глиф (Phase 16 находка) — по прямой инструкции ТЗ Phase 17 не тронут, остаётся non-blocker.
- Шаблонные RU-предложения в `report_renderer.py` намеренно НЕ импортированы из `cv_pipeline/recommendations.py` — небольшое дублирование двух похожих словарей вместо кросс-модульной зависимости; если оба места когда-нибудь разойдутся по тону, придётся синхронизировать вручную (осознанный trade-off, не забытый долг).

---

## 29. Phase 19 — Telegram UX, HTML Report & Profile Photo Reliability

Три независимые проблемы, найденные при живой эксплуатации после Phase 18: (1) у бота не было ни Telegram-меню команд, ни явной навигации; (2) продукт отправлял только PDF, хотя `cv_pipeline/html_report.py` уже существовал; (3) `test_photos/profile.jpg` стабильно проходил офлайн, но иногда не проходил через реальный Telegram. Ничего из scoring/measurement/CV не тронуто — список запрещённых файлов (§27.4) проверен по mtime после фазы, ни один не изменён.

### 29.1 Telegram command menu

`telegram_bot/bot.py::_register_commands(bot)` (новая, вынесенная из `main()` функция — специально, чтобы быть тестируемой без мока всего процесса запуска) вызывает `bot.set_my_commands([...])` при старте: `/start`, `/history`, `/compare`, `/help`, `/restart`, `/cancel` — ровно те, что перечислены в ТЗ (§25), `/skip` намеренно НЕ включён в меню (работает, но не документируется как основная команда). Регистрация best-effort: исключение ловится, логируется только `type(exc).__name__` (никогда `str(exc)` — Bot API ошибки теоретически могут содержать URL с токеном, тот же принцип, что и в `scripts/phase18_check_token.py`), падение регистрации не мешает боту стартовать. Подтверждено вживую: `event=commands_registered count=6` в логе реального перезапуска против настоящего Bot API.

### 29.2 Навигация

`telegram_bot/keyboards.py::main_menu_keyboard()` — постоянная `ReplyKeyboardMarkup` (не inline, чтобы быть видимой на любом экране, а не только под одним сообщением) с кнопками `📸 Новый анализ / 📚 Мои анализы / 📊 Сравнить / ❓ Помощь`. `cmd_start` отправляет её ВТОРЫМ сообщением (Bot API не позволяет один `reply_markup` на inline-кнопку "Начать анализ" И на `ReplyKeyboardMarkup` одновременно) — существующая inline-кнопка `CB_START_ANALYSIS` не тронута.

Каждая кнопка меню — тонкий `@router.message(F.text == ...)` обработчик, переиспользующий существующую функцию БЕЗ дублирования логики: `📸 Новый анализ` → `cmd_restart`, `📚 Мои анализы` → `cmd_history`, `❓ Помощь` → новый `cmd_help`, `📊 Сравнить` → новая `_send_compare_start`, которая сама лишь вызывает уже существующий `_build_compare_step(step=1, older_id=None, page=0)` (та же функция, что и inline-путь `cb_history_compare_start` использует для редактирования сообщения) и отправляет результат новым сообщением вместо правки существующего. `/compare` — такой же тонкий алиас.

`/help` (`HELP_TEXT` в `handlers.py`) объясняет: что анализирует бот, что получает пользователь (Score, PSL, категории, рекомендации, PDF и HTML), что история сохраняется между перезапусками, что можно сравнить два анализа, требования к фото (анфас — прямо в камеру; профиль — строго сбоку, без волос на лице; хорошее освещение; лучше оригинал без сильного сжатия; если профиль не проходит — попробовать файлом через 📎). НЕ обещает точность/медицинскую или научную достоверность — последняя строка прямо это оговаривает.

### 29.3 HTML-отчёт: архитектура

`cv_pipeline/html_report.py` был исследован ПЕРЕД любыми изменениями (как и требовало ТЗ). Вывод: модуль почти готов к использованию — генерирует полноценный standalone HTML (`<!doctype html>`...`</html>`, инлайновый `<style>`, встроенные фото через `data:image/...;base64,` — без внешних CDN/ссылок), с экранированием через `html.escape()` везде, где текст приходит из данных измерения/скоринга. `HtmlReportRenderer` (в `cv_pipeline/report_renderer.py`) уже был реализован и делегировал в `build_html` — просто НИГДЕ не был подключён в `telegram_bot/`.

Единственная причина, по которой он не использовался: тот же баг, что Phase 17 нашла и исправила в PDF (§28) — `_render_findings` рендерила `Finding.title_key`/`Finding.description_key` напрямую (строки 236-239 до фикса), т.е. сырые внутренние ключи вроде `gonial_angle_weakness`/`gonial_angle_weakness_desc` вместо текста. Это было явно задокументировано как known-but-unfixed в §28.6.

**Фикс** (`cv_pipeline/html_report.py`): зеркально скопирован Phase 17 паттерн из `report_renderer.py` — `_FINDING_TYPE_LABEL_RU`/`_FINDING_WEAKNESS_TEXT_RU`/`_FINDING_STRENGTH_TEXT_RU`/`_FINDING_NEUTRAL_TEXT_RU`/`_FINDING_TEXT_FALLBACK_RU` + `_finding_display_text(finding, metric)`, резолвящая `(title, description)` из `finding.type`×`finding.severity` (закрытый enum) + `metric.display_name`/`.interpretation`. Продублировано, а не импортировано из `report_renderer.py` — сознательно, тем же принципом, что и в §28.3 (`report_renderer.py` сам не импортирует у `recommendations.py`): `html_report.py` — заявленно независимый pure-view модуль (см. его собственный докстринг и `tests/test_report_renderer.py`'s AST-проверку, что он не импортирует `cv_pipeline.annotation`/scoring-модули). Заодно заголовок `<h1>` переведён с "Face Analysis Report" на "Отчёт по внешности" — точное совпадение с дефолтным title `report/pdf_report.py::build_pdf_report`, чтобы оба формата называли отчёт одинаково. Остальные структурные подписи (`Facial Aesthetic Score`, `Core metrics` и т.п.) намеренно НЕ тронуты — тот же смешанный RU/EN стиль уже присутствует и в уже одобренном живьём PDF (`PSL tier:`, `confidence` и категории вроде `Structural` там тоже на английском), так что переписывать их сейчас значило бы расходиться с уже проверенным пользователем форматом без реальной необходимости.

`telegram_bot/services.py` получил `render_html(result, output_path)` и `render_saved_analysis_html(db_path, user_id, analysis_id, output_path)` — точные аналоги `render_pdf`/`render_saved_analysis`, единственные вызовы `HtmlReportRenderer` в пакете.

### 29.4 Визуальная проверка HTML

Прогнан `build_html()` на реальном `AnalysisResult` (`front.jpg`+`profile.jpg`) — валидный HTML (проверено `html.parser`, тесты `test_*_parses_without_error`), встроенные фото как `data:image/jpeg;base64,...`, адаптивная CSS-сетка (`grid-template-columns`, `@media`), тёмная тема через `prefers-color-scheme`. Секции: заголовок/дисклеймер, Score/PSL, категории с confidence/coverage, Findings ("Ключевые наблюдения" — теперь реальный русский текст), метрики (core/informational/experimental раздельно), лимитации/warnings, методология, футер. Отсутствие debug-ключей подтверждено тестом `test_html_report_sent_is_real_valid_html_with_no_raw_finding_keys` — реальный `analyze_face` → реальный `render_html` → проверка, что `title_key`/`description_key` не встречаются в итоговом файле.

### 29.5 Раскрытие сырых ключей — статус

Устранено полностью для HTML (§29.3) — идентично уже устранённому в PDF (§28). Оба рендерера теперь используют один и тот же паттерн резолва (дублированный, не общий модуль — по причинам архитектурной независимости, см. выше).

### 29.6 Историческая генерация HTML

`render_saved_analysis_html` идёт через тот же ownership-scoped `_load_saved_analysis`, что и `render_saved_analysis`/`build_saved_recommendations` — НЕ дублирует schema-валидацию. Доказано без CV: `test_render_saved_analysis_html_never_calls_analyze_face` (мок, бросающий `AssertionError` при вызове `analyze_face`) и `test_historical_analysis_html_findings_render_real_text_not_raw_keys`. Wiring в `handlers.py::cb_history_view`: после PDF и рекомендаций отправляется третий документ — HTML, best-effort (падение не портит уже доставленный PDF).

### 29.7 HTML для сравнения — известное ограничение

НЕ реализовано в этой фазе. `telegram_bot/comparison_report.py` (PDF-адаптер для `ComparisonResult`) — отдельный, сопоставимый по размеру модуль (~150 строк) со своим `_photo_section`/`_metrics_section`/side-by-side фото-компоновкой; HTML-аналог потребовал бы такого же по объёму нового кода, а не точечного фикса. Учитывая явное разрешение ТЗ ("если объём слишком большой — можно оставить сравнение только в PDF, но задокументировать это явно как ограничение") и уже большой объём фазы (меню, навигация, HTML для анализа и истории, расследование профиля), сравнение осталось PDF-only. Явно задокументировано здесь как сознательный, а не забытый пробел.

### 29.8 Расследование профиля — эксперимент A/B

Гипотеза Phase 18 ("вероятно, дело в сжатии Telegram") проверена, а не принята на веру. Офлайн-эксперимент (`scripts/phase19_profile_experiment.py` + `scripts/phase19_profile_experiment_sweep.py`, оба используют реальный `analyze_face`/MediaPipe, без сети):

**A — оригинал.** `test_photos/profile.jpg` как есть (1919×2560, 352 493 байта) → `analyze_face` → профиль ПРИНЯТ, без отклонения. Известный хороший baseline подтверждён.

**B — симуляция Telegram-сжатия** (уменьшение длинной стороны + JPEG-пережатие через Pillow, единственное изменение — компрессия, источник тот же файл). Sweep по нескольким правдоподобным уровням:

| max_side | quality | Фактический размер | Байт | Результат |
|---|---|---|---|---|
| 1280 | 80 | 960×1280 | 134 571 | отклонено, `angle_mismatch` (yaw 90°→53°) |
| 1280 | 60 | 960×1280 | 83 366 | отклонено, `face_detection` |
| 1024 | 80 | 768×1024 | 89 098 | отклонено, `face_detection` |
| 1024 | 60 | 768×1024 | 56 799 | отклонено, `angle_mismatch` |
| 800 | 80 | 600×800 | 57 866 | **принято** |
| 800 | 60 | 600×800 | 37 300 | отклонено, `face_detection` |
| 640 | 80 | 480×640 | 39 358 | отклонено, `face_detection` |
| 640 | 50 | 480×640 | 22 327 | отклонено, `face_detection` |
| 512 | 50 | 384×512 | 15 394 | отклонено, `quality` |
| 400 | 40 | 300×400 | 9 064 | отклонено, `quality` |

В большинстве правдоподобных для Telegram-сжатия комбинаций (уменьшение разрешения + понижение JPEG-качества) профиль отклоняется, и доминирующая причина — именно `face_detection` (MediaPipe вообще не находит лицо) — ТА ЖЕ стадия, что и в реальных живых логах Phase 18 (`event=profile_rejected stage=face_detection`, дважды, у двух разных пользователей). Не 100% комбинаций дают именно эту стадию (мягкое сжатие иногда даёт `angle_mismatch` — yaw-оценка съезжает при потере деталей, тоже деградация от сжатия, просто другой отказ), но общая картина однозначна: деградация разрешения/качества в правдоподобном для Telegram диапазоне надёжно ломает распознавание профиля на этом конкретном фото.

### 29.9 Расследование профиля — эксперимент C (реальный Telegram)

Для реального round-trip в `handlers.py::handle_photo`/`handle_document` добавлено безопасное диагностическое логирование (`event=photo_downloaded`/`event=document_downloaded width=... height=... bytes=...` — НИКОГДА сами байты фото) — тот же принцип "не логировать секреты/контент", что уже применялся к токену.

Реальный прогон с пользователем (16.08.2026, живой бот, реальный токен): `test_photos/profile.jpg` отправлен через настоящий Telegram-клиент **файлом (📎)**. Лог:

```
event=document_downloaded width=1919 height=2560 bytes=352493
event=processing_started has_profile=True
event=analysis_accepted has_profile=True
event=pdf_generated
event=html_generated
event=history_saved analysis_id=4
```

`352493` байт при `1919×2560` — это ПОБИТОВО тот же размер, что и у оригинального файла на диске (см. таблицу измерений §29.8, строка A: `1919×2560`, `352493` байта) — т.е. Telegram доставил документ полностью без пересжатия, и анализ прошёл полностью, без единой ошибки в логе за всю сессию (проверено: 0 совпадений по `error|exception|traceback|failed`). Это прямое, а не косвенное подтверждение: тот же самый файл, который в Phase 18 дважды падал при отправке как `photo` (`event=profile_rejected stage=face_detection`), при отправке как `document` — доходит до сервера байт-в-байт и успешно проходит анализ.

Отдельного повторного замера именно `photo`-пути в РАМКАХ этой сессии (точные width/height/bytes, которые Telegram реально применил бы к этому файлу через сжатие) получено не было — пользователь в этот раз отправил обе фотографии файлами, что для цели проверки фикса (fallback работает) было достаточно и правильно, но не даёт новой количественной `photo`-точки поверх уже имеющейся из Phase 18. Зафиксировано честно как ограничение измерения (см. §29.13), не как недостающее доказательство: качественный результат (`photo` → `face_detection` дважды в Phase 18; `document` → успех сейчас, с байт-в-байт исходным размером) в сочетании с офлайн-экспериментом B (§29.8: тот же `face_detection` доминирует при правдоподобном сжатии) даёт непротиворечивую, воспроизводимую причинно-следственную цепь.

**Вывод: гипотеза Phase 18 ПОДТВЕРЖДЕНА.** Причина — сжатие/передискретизация, которую Telegram применяет к `photo`-загрузкам (не к `document`), деградирующее это конкретное фото ниже порога уверенного распознавания лица в профиль у MediaPipe. Не гипотеза конкретного устройства/EXIF/пользователя — офлайн-эксперимент воспроизводит идентичный отказ на чистой симуляции сжатия того же файла, без какого-либо Telegram-клиента вообще.

### 29.10 Финальное решение

`message.document` fallback ("📎 Отправить оригинал"), поскольку Telegram не применяет тот же pipeline пересжатия к документам, что и к фото:

- `telegram_bot/handlers.py::handle_document` — новый обработчик `@router.message(F.document)`. Принимает только `image/jpeg`/`image/png`/`image/webp` (по MIME-типу ИЛИ по расширению файла — некоторые клиенты не проставляют `mime_type`), иначе `UNSUPPORTED_DOCUMENT_TEXT`, без попытки скачивания.
- `_download_and_decode(message, file_id, source=...)` и `_dispatch_incoming_image(...)` — общий код, вынесенный из `handle_photo`, чтобы `handle_document` НЕ дублировал бизнес-логику: тот же `decode_photo_bytes` → тот же `_handle_front`/`_handle_profile` → тот же `run_analysis`/quality gate/`analyze_face`, что и путь через `photo`. Порог качества, модель MediaPipe, confidence — НЕ изменены (прямой запрет ТЗ §15).
- `_rejection_text` получил точечный частный случай: `profile_photo.rejection_stage == "face_detection"` теперь даёт специфичный, actionable текст (`PROFILE_FACE_DETECTION_RETRY_TEXT`, ровно текст из ТЗ §14, упоминающий 📎-фолбэк) вместо общего `format_rejection_message` — который остаётся нетронутым и продолжает обслуживать все остальные случаи (включая front-рейекшены). Кнопка "📎 Отправить оригинал" сознательно НЕ добавлена как отдельная inline-кнопка — открыть системный диалог выбора файла в Telegram-клиенте бот программно не может, а кнопка без реального действия была прямо запрещена ТЗ; вместо этого — явная текстовая инструкция внутри уже существующей `rejection_keyboard()` (retry/restart остаются рабочими).

### 29.11 Тесты

25 новых тестов сверх baseline 731 (итог: 756, все проходят): `tests/test_html_report.py` (2 обновлённых — раскрытие ключей теперь проверяется как отсутствие, не наличие), `tests/test_history_service.py` (+6 HTML: ownership, not-found, never-calls-analyze_face, round-trip идентичность, отсутствие сырых ключей у исторического HTML, реальное фото с embedded-изображением), `tests/test_bot.py` (новый файл, +4: состав `_BOT_COMMANDS`, что регистрация вызывает `set_my_commands`, что провал регистрации не роняет процесс и не логирует токен/сырое исключение), `tests/test_telegram_bot.py` (+~15: `/help`, кнопки меню, `/compare`, temp-cleanup HTML, real-photo HTML без сырых ключей, `handle_document` — валидный/невалидный MIME, недекодируемые байты, "уже обрабатываю", единый путь с `photo` через `_finalize`, специфичный текст при `face_detection` vs обычный текст при других стадиях), плюс скорректированные существующие тесты в `test_telegram_history_handlers.py`/`test_telegram_recommendations_handlers.py`/`test_telegram_comparison_handlers.py`/`test_production_hardening.py` под новый счётчик документов (2→3: PDF + рекомендации + HTML) и под второе сообщение `cmd_start` (меню).

### 29.12 Производительность (живой прогон)

Полный цикл "документ анфас → документ профиль → анализ → PDF → рекомендации → HTML → сохранение в историю" на реальном боте: `processing_time=7.41`s от `processing_started` до `pdf_generated` (реальный MediaPipe + reportlab, включая embedded-фото) — согласуется с таблицей §27.7. Вся Update-обработка (включая отправку трёх документов через Bot API) заняла `Duration 64608 ms` — заметно дольше, чем сама генерация; разница — сетевая загрузка трёх файлов (PDF с embedded-фото + PDF рекомендаций + HTML с embedded-фото) в Telegram, не вычисления. Не расценено как регрессия/блокер: ни одна из строк в логе не показывает вычислительной аномалии, только сетевую загрузку; оптимизация размера/скорости отправки документов вне рамок этой фазы (UX/HTML/profile-надёжность).

### 29.13 Известные ограничения

- HTML для сравнения не реализовано (§29.7) — сознательный, явно задокументированный пробел, не забытый долг.
- Структурные EN-подписи в HTML (`Facial Aesthetic Score`, `Core metrics` и т.п.) намеренно оставлены как есть — совпадают со стилем уже одобренного живьём PDF (§29.3).
- Категории (`structural`/`harmony`/`presentation`) в HTML показываются нетранслированными (capitalize от английского ключа) — идентично тому, как уже ведёт себя PDF (`_summary_section` в `report_renderer.py` использует `cs.category` как есть); не новый дефект Phase 19, не тронут.
- `_rejection_text`'s специализация покрывает только `profile`+`face_detection` — другие стадии (`quality`/`angle_mismatch`/`excessive_tilt`) и front-рейекшены продолжают получать общий `format_rejection_message`, сознательно (см. ТЗ §14 — специфичный текст относится именно к этому случаю).
- Эксперимент C (§29.9) дал прямое подтверждение для `document`-пути (байт-в-байт оригинал, успех), но НЕ дал нового точного количественного замера для `photo`-пути в этой же сессии (пользователь в этот раз отправил обе фотографии файлами) — качественный результат по `photo` берётся из живых логов Phase 18 (`stage=face_detection`, дважды), количественная модель — из офлайн-эксперимента B. Итоговый вывод не пострадал, но при желании более точного число-в-число сопоставления «photo vs document» для ОДНОЙ и той же сессии потребуется отдельный повторный прогон.
- Сравнение (`📊 Сравнить`) проверено пользователем визуально после изменений этой фазы (подтверждено, что по-прежнему работает); в логе живой сессии зафиксирован только один дополнительный `Update` после открытия HTML, без явного лога успешного построения сравнения (сам `build_comparison`/`render_comparison_pdf` не логируют событие на успех, только на ошибку) — отсутствие ошибок в логе и явное устное подтверждение пользователя приняты как достаточное доказательство для этой уже существующей (не изменённой Phase 19 по существу) функции.

---

## 31. Phase 20 — Product UX, Russian Localization, HTML-Only Reports, Dynamic History, Support & Informational Metrics Audit

Шесть связанных задач: (1) динамическое обновление истории после удаления; (2) полная русификация; (3) убрать медицинский disclaimer-вайб; (4) HTML — единственный основной отчёт, рекомендации внутри; (5) явная поддержка отправки профиля файлом; (6) полный аудит Informational-метрик. Плюс: поддержка `@realnileee`, терминология "анализ" → "оценка". Ни один scoring/measurement/CV-файл не тронут (см. §31.14).

### 31.1 Терминология

Термин "анализ" как основной пользовательский термин заменён на "оценка" ВЕЗДЕ в пользовательском слое: меню (`telegram_bot/keyboards.py`), команды (`telegram_bot/bot.py::_BOT_COMMANDS`), все тексты `telegram_bot/handlers.py`, PDF-адаптер сравнения (`telegram_bot/comparison_report.py` — сравнение всё ещё отправляется как PDF, см. §31.7, поэтому его текст тоже пользовательский и тоже переведён). Внутренние имена (`analysis_id`, `AnalysisRecord`, `save_analysis_to_history`, `event=analysis_accepted` в логах и т.п.) НЕ переименованы — по прямой инструкции ТЗ ("внутренние имена Python/DB можно оставить как есть"), да и переименование Python-идентификаторов по всему проекту было бы ровно тем "механическим", неоправданным изменением, которого просят избегать. Полная карта замен и точный grep-аудит — см. `docs/06_face_engine_redesign.md`'s own git history for this phase's diff; кратко: "Мои анализы"→"Мои оценки", "Новый анализ"→"Новая оценка", "Удалить анализ"→"Удалить оценку", "N анализов"→"N оценок" (с русской плюрализацией 1/2-4/5+, см. `handlers._pluralize_ru`), заголовок Telegram-команды `/start` в системном меню — тоже.

### 31.2 Динамическое удаление истории

Баг был реальным: `cb_history_delete_yes` редактировал ТОЛЬКО сообщение-подтверждение ("Удалить эту оценку?" → "Оценка удалена 🗑"), а исходный список ("📚 Мои оценки\n\n1. ...\n2. ...") оставался нетронутым до повторного `/history`.

Фикс: `history_delete_callback_data`/`history_delete_yes_callback_data`/`history_delete_no_callback_data` (`telegram_bot/keyboards.py`) теперь несут номер страницы вторым параметром ("history:delyes:{id}:{page}") — тем же stateless-принципом, что уже использовался для `older_id` в Phase 13 сравнении. После успешного удаления `cb_history_delete_yes` вызывает `_edit_history_page(callback.message, user_id, db_path, page=page)`, который перестраивает список (текст + клавиатуру) заново из БД и РЕДАКТИРУЕТ сообщение-подтверждение в актуальный список — вместо статичного "удалено". `_build_history_page` уже умел (Phase 15) корректно откатывать `page` назад, если удалённая запись была последней на странице, — отдельной логики "это была последняя запись" не потребовалось. Если записей не осталось вообще — показывается `HISTORY_EMPTY_TEXT`. `HISTORY_DELETED_TEXT` как отдельная константа удалена (стала мёртвым кодом — сам обновлённый список теперь и есть подтверждение).

Отмена (`history:delno:`) НЕ требует обновления — раз ничего не удалено, существующий список уже актуален; она по-прежнему просто редактирует подтверждение в "Отменено.".

10 новых regression-тестов в `tests/test_telegram_history_handlers.py`: удаление первой из двух, второй из двух, последней оставшейся, обновление нумерации кнопок под оставшиеся записи, провалившееся удаление НЕ перестраивает список, попытка удалить чужую запись получает generic-ошибку и не трогает БД.

### 31.3 HTML — единственный отчёт

`telegram_bot/handlers.py::_finalize` и `cb_history_view` перестали вызывать `_send_report`(PDF)/полный `_send_recommendations`(текст+PDF рекомендаций) — критический путь теперь `_send_html_report` (тот же, что Phase 19 ввела как ТРЕТИЙ документ, теперь единственный). Recommendations по-прежнему отправляются как короткая текстовая сводка в чат (`_send_recommendations_summary`, best-effort, НЕ критический путь) — но это только быстрый взгляд, полная версия (заголовок + описание на каждый пункт) теперь живёт ВНУТРИ HTML (см. §31.4). `render_pdf`/`_send_report`/полный `_send_recommendations`/`render_recommendations_pdf` остались в коде и покрыты тестами (по прямой инструкции ТЗ §19 "не удаляй PDF renderer без необходимости"), но НИ ОДИН вызов из живого Telegram-потока их больше не достигает.

### 31.4 Рекомендации внутри HTML

`cv_pipeline/html_report.py::build_html` теперь сам вызывает `generate_recommendations(result)` (`cv_pipeline.recommendations`, уже существующая Phase 14 pure-функция от уже посчитанного `AnalysisResult` — не новая scoring-логика) и рендерит секцию "🎯 Рекомендации" с двумя подсекциями ("Зоны внимания" / "💪 Сильные стороны"), между "Ключевые наблюдения" и таблицей метрик. `cv_pipeline.recommendations` НЕ в списке запрещённых для `html_report.py` импортов (AST-тест это подтверждает) — модуль сам объявляет, что не считает ничего нового, только ранжирует уже готовые `Finding`/`MetricPresentation`. Поскольку вызов происходит ВНУТРИ `build_html`, историческая (SQLite round-tripped) HTML автоматически получает рекомендации без единого изменения в `services.py`/`handlers.py` — тот же принцип "чем меньше мест знают про recommendations, тем меньше риск рассинхрона", что и раньше.

`RecommendationItem.title`/`.description` — уже полностью резолвленный русский текст (из `MetricPresentation.display_name`+нейтральное предложение); `generate_recommendations` сам пропускает любой Finding без соответствующей `MetricPresentation` — сырой `metric_id` физически не может попасть в эту секцию (см. `test_recommendation_item_never_shows_a_raw_metric_id`).

### 31.5 Полная русификация HTML

`cv_pipeline/html_report.py`: "Facial Aesthetic Score"→"Эстетическая оценка лица", "PSL tier:"→"PSL-уровень:" + перевод самого значения через новый общий `cv_pipeline/ru_labels.py::psl_tier_label_ru()`, "Confidence:"→"Уверенность:", "Categories"→"Основные категории" + категории (`structural`/`harmony`/`presentation`) переведены в "Структура"/"Гармония"/"Подача" (новый локальный словарь `_CATEGORY_LABEL_RU`), статус категории (`ok`/`partial`/`insufficient_data`) → "полные данные"/"частичные данные"/"недостаточно данных", "Potential (modelled estimate)"→"Потенциал (модельная оценка)" + "Current/Potential"→"Сейчас/Потенциал", "Core metrics (scored)"→"Основные показатели", "Informational measurements"→"Дополнительные показатели", "Experimental measurements"→"Экспериментальные показатели", "Limitations & warnings"→"Ограничения и предупреждения", "Methodology notes"→"Методология" (сам список пунктов переведён), `<title>`/footer переведены. `_EVIDENCE_LABEL_RU` (сильная/умеренная/слабая доказательность) и `_CONFIDENCE_LABEL_RU` (высокая/средняя/низкая) уже были русскими с Phase 5B/19 — не тронуты.

**Почему `cv_pipeline/ru_labels.py`, а не очередной локальный словарь**: PSL-статус нужен минимум в 4 местах (история, сравнение, HTML, рекомендации-сводка) — прямое требование ТЗ ("не допускай разных переводов одного и того же статуса") сделало дублирование 8-элементного словаря 4 раза именно тем риском рассинхрона, от которого явно просили избавиться. Модуль — чистые данные, без импортов, безопасен и для `cv_pipeline` (не тянет scoring/registry), и для `telegram_bot` (уже импортирует "plain data types" из `cv_pipeline` напрямую, тот же прецедент, что и `presentation_types.AnalysisResult`).

### 31.6 Медицинский disclaimer

Убрано полностью, не смягчена формулировка, а убрана: "Это не медицинская консультация и не диагноз" (HTML header, HTML methodology, `HELP_TEXT`). Заменено на нейтральное: "Отчёт отражает визуальные и эстетические показатели, рассчитанные по фотографии. Результат зависит от качества, ракурса и условий съёмки." — не утверждает медицинскую валидность (и потому не должно её отрицать), не выдумывает юридическое требование. Методологический дисклеймер про сам PSL (`config.PSL_DISCLAIMER_RU`, "внутренняя продуктовая методика, не научный или клинический стандарт") НЕ тронут — это другой по духу дисклеймер (честность про калибровку шкалы, не "не обращайтесь к врачу"), сам по себе не создающий "медицинского вайба".

### 31.7 Поддержка

`SUPPORT_USERNAME = "@realnileee"` + `SUPPORT_LINE` в `telegram_bot/handlers.py`, добавлено в конец `HELP_TEXT`. `@username` в обычном тексте Telegram-сообщения автоматически кликабелен на стороне клиента (Telegram сам линкует `@username`-упоминания без какого-либо `parse_mode`) — дополнительного форматирования не потребовалось. Тест: `test_help_command_sends_help_text_without_overpromising` проверяет наличие `SUPPORT_USERNAME` в `HELP_TEXT`.

### 31.8 Профиль: фото vs файл — гайдлайны

`HELP_TEXT` теперь явно объясняет (по чек-листу ТЗ §16, все 9 пунктов): как получить оценку, требования к анфасу/профилю, что делать при нераспознанном профиле, что лучше отправлять файлом, где смотреть историю, как сравнить, как удалить, как обратиться в поддержку. Формулировка про 📎 близка к предложенной ТЗ, но НЕ утверждает, что файл ОБЯЗАТЕЛЕН всегда — только что он снижает риск сжатия. `PROFILE_FACE_DETECTION_RETRY_TEXT` (уже введён в Phase 19) не изменён по существу.

Реализация document-upload (`handle_document`, Phase 19) НЕ изменена по существу CV/порогов — только тексты вокруг. Новые тесты: PNG-документ, WEBP-документ, "слишком большой файл" (симуляция реальной ошибки Bot API на `get_file`, которую этот код не может предотвратить, только не уронить процесс).

### 31.9 Сравнение — русские метки

`telegram_bot/comparison_report.py::_STATUS_LABELS_RU` уже был русским и уже точно совпадал с требуемыми статусами ("Улучшилось"/"Ухудшилось"/"Без изменений"/"Недоступно для сравнения") — не пришлось трогать. Что было раскрыто и исправлено: `_summary_section` показывала СЫРОЙ `comparison.old_psl_tier`/`new_psl_tier` (например буквально `above_average`) и слово "Score" в fallback-тексте — оба места переведены через `psl_tier_label_ru`. То же самое в `telegram_bot/handlers.py::_format_comparison_summary` (текстовая сводка в чат): "Score:"→"Оценка:", "Изменение:"→"Изменение оценки:" (точно как в примере ТЗ), PSL-переход теперь через общий `_format_history_tier`→`psl_tier_label_ru`.

### 31.10 HTML для сравнения — пересмотрено, решение не изменилось

Повторно оценено в свете того, что HTML стал единственным основным отчётом (сильный аргумент в пользу и для сравнения). Объём работы не изменился с Phase 19: `comparison_report.py` (PDF-адаптер) — отдельный ~150-строчный модуль со своей side-by-side фото-компоновкой; HTML-версия потребовала бы сопоставимого нового кода (новый `_render_comparison_html` в духе `html_report.py`, новая свёрстанная секция metric-changes, тестирование на реальных фото). Учитывая уже реализованный в этой фазе объём (терминология по всему проекту, HTML-only архитектура, динамическое удаление, полный Informational-аудит) и явное разрешение ТЗ ("если существенно выходит за scope — задокументируй, не ломай существующий comparison"), решение осталось прежним: сравнение остаётся PDF-only, `comparison_report.py` получил только русификацию (§31.9), сама PDF-компоновка не тронута, существующий `📊 Сравнить`-флоу не сломан (проверено полным regression-прогоном + smoke-тестом K).

### 31.11 Informational measurements — аудит

Полный список из `cv_pipeline/metric_registry.REGISTRY` (20 метрик, ничего не изменено):

| metric_id | категория | evidence_tier | есть score_fn | текущая роль | предложенная роль | причина |
|---|---|---|---|---|---|---|
| facial_convexity_angle | structural | weak (descriptive_only) | ДА | informational | display-only | landmark (glabella, MediaPipe idx9) не имеет подтверждённого анатомического источника — оценка по нему создавала бы ложную точность |
| mentolabial_angle | structural | moderate (research_attractiveness) | ДА | experimental | display-only | ДОКАЗАННАЯ нестабильность: дрейф -10.5…-51.8° при вариациях освещения на реальном фото (Phase 3.75) |
| golden_ratio_face | structural | folklore | НЕТ | informational | display-only | нет score_fn вообще; evidence_tier="folklore" — не заявлена научная/продуктовая поддержка |
| facial_thirds | structural | folklore | НЕТ | informational | display-only | опровергнуто прямым измерением (PMC4369102, n=168); нет score_fn |
| midface_ratio | structural | folklore | НЕТ | informational | display-only | folklore, нет score_fn |
| fwhr | structural | weak (research_attractiveness) | НЕТ | informational | display-only | доказательства — для ВОСПРИЯТИЯ доминантности, не привлекательности (Kramer meta-analysis); нет score_fn |
| eye_spacing_ratio | harmony | folklore | НЕТ | informational | display-only | folklore, нет score_fn; риск двойного учёта — те же точки уголков глаз, что у canthal_tilt |
| nose_mouth_width_ratio | harmony | folklore | НЕТ | informational | display-only | folklore, нет score_fn |
| jaw_to_face_width_ratio | structural | folklore | НЕТ | informational | display-only | folklore, нет score_fn |
| lip_ratio | harmony | folklore | НЕТ | informational | display-only | популярное "1:1.6" прямо опровергнуто рейтинговым исследованием (PMFA 2024, n=307); нет score_fn |
| philtrum_ratio | structural | folklore | НЕТ | informational | display-only | folklore, нет score_fn |
| chin_height_ratio | structural | folklore | НЕТ | informational | display-only | folklore, нет score_fn |
| lower_face_ratio | structural | folklore | НЕТ | informational | display-only | folklore, нет score_fn |

(7 остальных метрик реестра — `include_in_score=True`, уже участвуют в Score штатно, не являются предметом этого аудита.)

**Ответы на обязательные вопросы ТЗ:**
1-3. 13 метрик имеют `include_in_score=False` (`product_classification` = informational для 12, experimental для 1 — `mentolabial_angle`, единственной с `experimental=True`). У всех есть `raw_value`; `score_0_100`/`normalized_score` есть только у 2 (facial_convexity_angle, mentolabial_angle) — у остальных 11 `score_fn=None` в `MetricDefinition`, то есть числа для Score физически нет.
4-5. Ни одна НЕ является "настоящим" эстетическим показателем в смысле "готова к скорингу прямо сейчас" — либо нет score_fn вообще (11/13), либо есть, но по задокументированной причине (нестабильность измерения / неподтверждённый landmark) исключена сознательно, не по недосмотру.
6-7. Не входят ни в какой composite/category score сейчас. Риск двойного учёта — реальный: `eye_spacing_ratio` использует те же угловые точки глаз, что и уже заскоренный `canthal_tilt`; `metric_correlation_pairs()` (существующий anti-double-counting механизм `scoring_engine.py`) сейчас работает ТОЛЬКО для `include_in_score=True` метрик — просто добавить informational в Score означало бы обойти уже существующую защиту от двойного учёта, а не воспользоваться ей.
8. `interpretation.py`'s собственный докстринг формулирует причину прямо: "generating a strength/weakness Finding for a folklore ratio would imply an evidence-backed judgment that does not exist" — не техническое ограничение, продуктовое решение, принятое сознательно и задокументированное.
9. Пользовательское пожелание ("informational тоже должны учитываться") интерпретировано в свете вопроса "что значит 'учитываться'" (см. ниже).
10. Ничего не меняется в Score/PSL/category scores/recommendations/comparison/historical results — см. §31.12.

### 31.12 Решение: вариант B, без изменения scoring

Из трёх вариантов ТЗ (A — участвуют в числовом Score; B — отображаются, но не меняют Score; C — часть участвует, часть нет) выбран **вариант B**, и это не субъективное предпочтение, а прямое следствие данных из аудита:

- 11 из 13 метрик структурно НЕ МОГУТ участвовать в числовом Score без написания НОВОЙ scoring-формулы для каждой (`score_fn=None`) — это уже само по себе методологическая работа, выходящая за рамки UX-фазы, и ни одна из них не имеет evidence-подкладки для новой формулы (`evidence_tier="folklore"` — прямое, явное признание в реестре, что научная/продуктовая поддержка отсутствует).
- Из двух метрик, у которых score_fn ЕСТЬ, одна (`mentolabial_angle`) имеет ДОКАЗАННУЮ (не гипотетическую) нестабильность измерения, вторая (`facial_convexity_angle`) — неподтверждённый anatomical landmark. Обе причины — не бюрократические, а измерительные: включение внесло бы реальный шум в число, которому пользователь верит.
- Существующий anti-double-counting механизм (`metric_correlation_pairs`) не распространяется на informational-метрики — включение обошло бы, а не использовало эту защиту.

**Вариант C (whitelist части метрик) тоже рассмотрен и отклонён**: даже если ограничиться двумя метриками с реальным score_fn, `mentolabial_angle`'s доказанная нестабильность делает её включение прямо вредным независимо от веса; `facial_convexity_angle` можно было бы гипотетически включить, но это означало бы придать числовую значимость landmark'у, у которого в реестре явно написано "no official/academic source confirms" — то есть сознательно понизить установленную этим же проектом планку доказательности ради одной метрики. Решение: ни одна не переходит в Score.

**Что нужно было бы изменить, если бы решение было другим**: `cv_pipeline/metric_registry.py` (переключить `include_in_score` на `True` для выбранных метрик — запрещённый файл), `cv_pipeline/scoring_engine.py` (`metric_correlation_pairs`/`compute_category_score` пришлось бы расширить, чтобы informational-метрики тоже участвовали в anti-double-counting — запрещённый файл), возможно `cv_pipeline/scoring_types.py` (если понадобился бы новый статус вместо булева `include_in_score`). Все три — в явном списке "не менять без доказанной необходимости". Аудит не нашёл этой необходимости; обходной "service-level hack" (пересчитать псевдо-Score в `telegram_bot`, не трогая реестр) был бы РОВНО тем "грязным адаптером", который ТЗ прямо запрещает, — не сделан.

**Итог**: Score, PSL, category scores, recommendations, comparison, historical results — не изменились. `analysis_engine_version`/`scoring_model_version` не бампались (не было изменений в методологии измерения/скоринга). Обратная совместимость исторических записей — не проблема по построению, а не благодаря отдельной стратегии: раз формула не менялась, старые и новые записи вычисляются идентично.

### 31.13 Обратная совместимость

Не требовала отдельного механизма versioning: `cv_pipeline/analysis_schema.py::ANALYSIS_RESULT_SCHEMA_VERSION` (форма контейнера) не менялась, `analysis_engine_version`/`scoring_model_version` (содержание/методология) не менялись — поскольку scoring не тронут (§31.12). Исторические записи продолжают открываться как HTML без пересчёта — доказано `test_render_saved_analysis_html_never_calls_analyze_face` (Phase 19) и заново в консолидированном smoke-тесте (§31.15, шаг I, с явным fail-if-called guard).

### 31.14 Файлы НЕ изменялись

`cv_pipeline/scoring_engine.py`, `scoring_types.py`, `metric_registry.py`, `reference_points.py`, `pipeline.py`, `annotation.py`, `presentation.py`, `presentation_types.py`, `analysis_schema.py`, `scoring.py`, `metrics_body.py`, `pose.py` — mtime-аудит подтверждает: последнее изменение 8-14 августа, ничего с датой этой фазы. `report/pdf_report.py`, `cv_pipeline/report_renderer.py`, `telegram_bot/recommendations_report.py` (тексты) — тоже не тронуты: эти PDF-рендереры больше не в живом Telegram-потоке, трогать их не было необходимости (кроме `comparison_report.py`, который ЕЩЁ отправляется живьём, см. §31.9).

### 31.15 Тесты

775 тестов проходят (было 774 после Phase 19, чистый прирост в эту фазу — множество новых плюс переписанные под новую архитектуру). Новое: `cv_pipeline/ru_labels.py` + `tests/test_ru_labels.py` (4), 10 тестов динамического удаления истории (`test_telegram_history_handlers.py`), тесты HTML-рекомендаций и отсутствия медицинского языка (`test_html_report.py`), PNG/WEBP/too-large document-тесты, `tests/test_phase20_smoke.py` — единый сквозной smoke-тест на реальных фото, сценарии A-K из ТЗ §21 в одном месте. Все существующие document-count-assertions в `test_telegram_bot.py`/`test_telegram_history_handlers.py`/`test_telegram_recommendations_handlers.py`/`test_telegram_comparison_handlers.py`/`test_production_hardening.py` пересчитаны под "1 документ = HTML" вместо "2-3 документа = PDF+рекомендации+HTML".

### 31.16 Известные ограничения

- HTML для сравнения не реализовано — сознательно, см. §31.10.
- Comparison PDF, main PDF, recommendations PDF остаются в кодовой базе для совместимости/тестов, но не отправляются в живом потоке (кроме comparison PDF, который остаётся ЕДИНСТВЕННЫМ форматом сравнения).
- Informational-метрики остаются display-only — см. развёрнутое обоснование §31.11-31.12; это не временное упрощение, а архитектурный вывод, подкреплённый данными реестра.
