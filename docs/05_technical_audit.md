# Технический аудит текущей системы (2026-08-12)

Аудит проведён путём построчного чтения всего исходного кода проекта (не по памяти) и точечных `grep`-проверок по всему репозиторию. Ссылки на код — в формате `file.py:LINE → function()`. Там, где вывод сделать нельзя без дополнительного файла, это указано явно.

**Главный вывод, который нужно знать до чтения всего остального: Telegram-бота в проекте нет.** `grep -rli "telegram|aiogram|bot_token|TeleBot"` по всем `.py`-файлам репозитория (вне `.venv`) вернул ноль совпадений. Всё, что описано ниже, — это CV/scoring/PDF-библиотека (`cv_pipeline/`, `report/`) плюс один демонстрационный скрипт (`scripts/generate_sample_report.py`), который жёстко читает 6 конкретных файлов из `test_photos/` по именам. Ни одного `handlers.py`, `main.py` бота, `requirements.txt`-записи `aiogram`/`python-telegram-bot`, конфига токена — нет нигде.

---

## 1. Architecture overview

```
looksmax-bot/
├── cv_pipeline/          # вся CV/метрики/скоринг-логика, чистый Python, без Telegram
│   ├── geometry.py        # distance/angle/ratio примитивы
│   ├── quality.py         # blur/exposure/resolution гейт (НЕ подключён к пайплайну отчёта)
│   ├── landmarks.py       # MediaPipe Face Landmarker wrapper + yaw/pitch/roll
│   ├── pose.py             # MediaPipe Pose wrapper (33 keypoints тела)
│   ├── metrics_face.py     # symmetry, canthal tilt, gonial angle, nasolabial, facial convexity, skin homogeneity, averageness
│   ├── metrics_body.py     # shoulder/hip ratio, tilts, CVA, arm symmetry, standing lean, knee offset
│   ├── popular_ratios.py   # golden ratio, thirds, midface, fWHR, eye spacing, lip ratio, E-line, hunter eyes и т.д. (все — "folklore")
│   ├── face_shape.py       # классификация формы лица + рекомендации причёски
│   ├── facial_hair.py      # эвристика "есть ли борода" (edge-density)
│   ├── scoring.py          # нормализация raw→0-100 + взвешенное среднее
│   └── gates.py            # quality+angle гейт загрузки фото (НЕ вызывается из пайплайна отчёта)
├── report/
│   ├── annotate.py         # рисует линии/точки измерений на фото (cv2)
│   └── pdf_report.py       # сборка PDF (ReportLab), таблицы, score-бейдж, кликабельные ссылки
├── scripts/
│   ├── generate_sample_report.py   # ЕДИНСТВЕННАЯ точка оркестрации всего пайплайна целиком
│   ├── validate_face_pipeline.py   # ручной диагностический скрипт (print, не тест)
│   └── validate_pose_pipeline.py   # то же для тела
├── tests/                  # 94 pytest-теста, преимущественно на синтетических координатах
├── docs/                   # 4 планировочных .md-файла (не код)
├── models/                 # face_landmarker.task, pose_landmarker.task (официальные MediaPipe модели)
├── test_photos/            # 6 фото одного человека, используемых как fixture И как вход демо-скрипта
├── output/sample_report.pdf
└── requirements.txt         # ТОЛЬКО mediapipe, opencv-python, numpy, pytest
```

Telegram-слой, воркер-очередь, хранилище фото/пользователей, конфиги, .env, внешние API — отсутствуют полностью. Всё, что в исходном ТЗ аудита названо "Telegram bot handlers", "конфиги", "временные/служебные файлы" (в смысле бот-инфраструктуры) — не существует. `requirements.txt` (`requirements.txt:1-4`) не содержит даже `reportlab`/`pypdf`/`Pillow`/`weasyprint`/`jinja2` — библиотеки, которые реально используются в `report/pdf_report.py` и были доустановлены вручную в venv, но не зафиксированы в файле зависимостей. **Чистая установка по `requirements.txt` не сможет запустить `scripts/generate_sample_report.py`.**

### Pipeline (то, что реально есть)

```
PHOTO INPUT (жёстко заданные пути в test_photos/, cv2.imread)
   → preprocessing:              НЕТ (см. §11) — только BGR→RGB конвертация перед detection
   → face/body detection:        cv_pipeline/landmarks.py:75 FaceLandmarkExtractor.extract()
                                   cv_pipeline/pose.py:67 PoseLandmarkExtractor.extract()
   → landmarks:                  468/478 точек лица (MediaPipe Tasks API) / 33 точки тела
   → measurements:                cv_pipeline/metrics_face.py, metrics_body.py, popular_ratios.py
   → derived ratios:               те же файлы (ratio/angle функции)
   → individual scores (0-100):    cv_pipeline/scoring.py (score_*)
   → category (section) scores:    scripts/generate_sample_report.py (_section_score(), 4 раза)
   → overall score:                scripts/generate_sample_report.py:311-319 (среднее 4 секций)
   → recommendations:               ЖЁСТКО ЗАШИТЫЙ ТЕКСТ в MetricRow(...note=...) — не генерируется динамически
   → visualization:                 report/annotate.py (cv2.line/circle поверх фото)
   → PDF:                           report/pdf_report.py (ReportLab)
   → Telegram delivery:             НЕ СУЩЕСТВУЕТ
```

---

## 2. Face analysis — полная таблица метрик

Таблица построена по фактическому коду, не по списку из ТЗ. Столбец "В score?" — реально ли значение попадает в `SubScore(...)` в `scripts/generate_sample_report.py`, а не просто отображается в таблице PDF.

| Параметр | Файл:строка | Функция | Входные данные | Формула | Норм. (score) | Tier | Вес (`EVIDENCE_WEIGHTS`) | В score? |
|---|---|---|---|---|---|---|---|---|
| Симметрия лица | `metrics_face.py:42` | `facial_symmetry_asymmetry_score` | все landmarks, ось = среднее x oval | зеркалим облако точек по вертикали, nearest-neighbor расстояние / ширина лица | `scoring.py:60 score_symmetry`, linear 0→100 / 0.15→0 | weak | 0.3 | Да (front) |
| Канторальный тилt Л/П | `metrics_face.py:100` | `canthal_tilt_degrees` | inner/outer угол глаза (extremum по x от midline) | `atan2(dy, |dx|)` | `scoring.py:65`, band 4-12°, falloff 25° | moderate | 0.7 | Да, как среднее (L+R)/2 |
| Гониальный угол (front) | `metrics_face.py:158` | `gonial_angle_estimate` | extremum-поиск на face oval | угол в gonion между ramus_ref и chin | `scoring.py:74` band 125-135°, falloff 25° | moderate | 0.7 | **НЕТ** — считается внутри `compute_face_metrics`, но отчёт эти поля не читает (см. §17, dead code) |
| Гониальный угол (profile) | то же, вызвано с profile-landmarks | `gonial_angle_estimate` | то же, с фото профиля | то же | то же | moderate | 0.7 | Да (профиль-секция), если нет бороды |
| Носогубный угол | `metrics_face.py:229` | `nasolabial_angle_estimate` | nose_tip, subnasale, upper_lip (только profile) | угол в subnasale | band 90-120°, falloff 20° | moderate | 0.7 | Да |
| Выпуклость профиля | `metrics_face.py:271` | `facial_convexity_angle` | brow, subnasale, chin | угол в subnasale | band 115-150°, falloff 25° (откалибровано под сам метод, не под учебник) | moderate | 0.7 | Да |
| Однородность кожи | `metrics_face.py:299` | `skin_homogeneity_score` | face oval минус глаза/губы (convex hull) | std L-канала Lab | band 15→100, 60→0 | **strong** | 1.0 | Да |
| Averageness | `metrics_face.py:345` | `averageness_distance` | требует `population_mean_px` — внешний датасет | Procrustes-расстояние | — | strong | 1.0 | **НЕТ. Функция существует, но `population_mean_px` нигде в проекте не передаётся — параметр всегда `None`, поле `FaceMetrics.averageness` всегда `None`.** |
| Золотое сечение лица | `popular_ratios.py:46` | `golden_ratio_face` | face oval top/bottom/left/right | length/width | band 1.05-1.35 (НЕ 1.618! см. §7) | folklore | 0.15 | Да |
| Трети лица | `popular_ratios.py:63` | `facial_thirds_ratio` | brow, subnasale, chin | (brow→subnasale)/(subnasale→chin) | band 0.85-1.15 | folklore | 0.15 | Да |
| Мидфейс | `popular_ratios.py:73` | `midface_ratio` | cheekbone width, brow, subnasale | width/height | band 1.8-2.3 (НЕ 1.0!) | folklore | 0.15 | Да |
| fWHR | `popular_ratios.py:88` | `fwhr` | cheekbone width, brow, upper_lip | width/height | band 1.7-2.2 | folklore | 0.15 | Да |
| Расстояние между глазами | `popular_ratios.py:112` | `eye_spacing_ratio` | inner corners, eye width | gap/avg_eye_width | band 0.85-1.15 | folklore | 0.15 | Да |
| Рот/нос | `popular_ratios.py:134` | `nose_mouth_width_ratio` | nose extrema, mouth extrema | mouth_w/nose_w | band 1.4-1.7 | folklore | 0.15 | Да |
| Точёная челюсть | `popular_ratios.py:151` | `jaw_to_face_width_ratio` | jaw band, cheekbone band | jaw_w/cheek_w | band 0.72-0.88 | folklore | 0.15 | Да |
| Пропорции губ | `popular_ratios.py:171` | `lip_ratio` | lips extrema, "seam" = ср. y углов рта | lower/upper height | band 1.4-1.8 | folklore | 0.15 | Да |
| Профиль губ (E-line) | `popular_ratios.py:201` | `e_line_lip_offsets` | nose_tip, chin, upper/lower lip | signed cross-product offset / face_height | **НЕТ функции `score_e_line`** | folklore | — | **НЕТ. Отображается (2 числа), но score не считается вообще — нет score_-функции в scoring.py.** |
| Филтрум | `popular_ratios.py:224` | `philtrum_ratio` | subnasale, upper_lip, nose_tip-chin | dist/face_h | band 0.03-0.09 | folklore | 0.15 | Да |
| Высота подбородка | `popular_ratios.py:235` | `chin_height_ratio` | lower_lip, chin, nose_tip-chin | dist/face_h | band 0.35-0.55 | folklore | 0.15 | Да |
| Нижняя треть лица | `popular_ratios.py:245` | `lower_face_ratio` | subnasale, chin, nose_tip-chin | dist/face_h | band 0.75-0.95 | folklore | 0.15 | Да |
| Hunter eyes | `popular_ratios.py:262` | `hunter_eyes_indicator` | canthal_tilt L/R (уже посчитанные), eye bbox aspect | bool: `tilt>3 and aspect>2.6` | — | folklore | — | **НЕТ. Только текст в таблице, в `sub_scores` списке (`generate_sample_report.py:101-113`) отсутствует.** |
| Форма лица (oval/round/...) | `face_shape.py:104` | `classify_face_shape` | forehead/cheekbone/jaw band width | if/elif пороги | — | — | — | **НЕТ, не число, не входит в score в принципе** |
| Ширина лба/скул/челюсти (px) | `face_shape.py:59` | `face_shape_band_points` | face oval band extrema | ширина полосы в пикселях | — | weak (по коду в отчёте помечено) | — | **НЕТ** — сырые px-значения, используются только как вход для других формул |

**Метрики из списка ТЗ, которых в коде нет вообще** (ни как функция, ни как заглушка): facial fifths, bigonial width (отдельно от gonial angle), ramus length как отдельная метрика, chin-to-philtrum как отдельное отношение (философски близко к `lower_face_ratio`, но не то же самое), eyebrow angle (только положение брови как *точка*, не угол брови), eye aspect ratio как самостоятельная метрика лица (есть только внутри `hunter_eyes_indicator`, не отдельно), mentolabial angle, cervicomental angle, maxilla-related измерения, forehead projection, nasal projection как отдельная метрика (есть только косвенно через `facial_convexity_angle`/E-line).

---

## 3. Landmark system

- Модель: **MediaPipe Face Landmarker, Tasks API** (`mediapipe.tasks.python.vision.FaceLandmarker`), НЕ legacy `solutions.face_mesh`. Файл модели — `models/face_landmarker.task`, официальный, скачан с `storage.googleapis.com/mediapipe-models/...` (см. комментарии в `landmarks.py`).
- Количество точек: 468 или 478 (с иридой) — код нигде явно не фиксирует число, берёт `len(result.face_landmarks[0])` неявно через `np.array([[lm.x, lm.y, lm.z] for lm in face]...)` (`landmarks.py:87`). Формально может быть и то, и другое в зависимости от версии модели — **не зафиксировано жёстко**.
- Индексы: НЕ хардкожены вручную. Все именованные группы (`LEFT_EYE_INDICES`, `RIGHT_EYE_INDICES`, `FACE_OVAL_INDICES`, `LIPS_INDICES`, `NOSE_INDICES`, `LEFT/RIGHT_EYEBROW_INDICES`) получены программно из `mediapipe.solutions.face_mesh.FACEMESH_*` connection-констант (`landmarks.py:33-40`). Это снимает риск "неверного индекса группы", но НЕ снимает риск "неверной анатомической интерпретации точки внутри группы" (см. ниже).
- **Внутри каждой группы конкретная анатомическая точка (например, "кончик носа", "субназале") выбирается эвристикой extremum**, а не по named index:
  - `nose_tip` = точка группы NOSE с максимальным `|x - center_x|` (протрузия) — `metrics_face.py:210-211`.
  - `subnasale` = точка группы NOSE с максимальным y — `metrics_face.py:225-226`.
  - `chin` = точка face oval с максимальным y — встречается **отдельно реализовано минимум в 6 местах** (см. §18, дублирование).
  - `brow` = точка объединённых eyebrow-групп с минимальным y — `popular_ratios.py:29-34`.
  - eye inner/outer corner = extremum по расстоянию до midline — `metrics_face.py:85-97`.
  - upper/lower lip = extremum по y внутри LIPS group — используется в 3+ разных местах с разными локальными реализациями (`nasolabial_angle_points`, `lip_ratio_points`, и косвенно `e_line_points`).

  Это осознанный дизайн (задокументирован в докстрингах как "generic extrema, not hand-picked index"), но у него есть цена: extremum-поиск **не гарантирует одну и ту же физическую точку между кадрами**. При небольшом изменении позы/выражения лица "самая нижняя точка группы NOSE" может перескочить с одного соседнего вертекса на другой — то есть даже при "той же" анатомии дискретный extremum может дать разный индекс на двух почти одинаковых фото. Это **не проверено тестами** (нет теста на стабильность extremum-выбора при малых пертурбациях landmark-облака).

- **Преобразование координат:** только `normalized [0,1] × image_width/height → pixel` (`landmarks.py:50-55`, `pose.py:44-48`). Никакого выравнивания (alignment), affine-преобразования, 3D-реконструкции, компенсации перспективы — нет нигде в коде.
- **yaw/pitch/roll:** извлекаются (`landmarks.py:105-123 euler_angles_from_pose_matrix`), но **используются только для классификации ракурса** (`classify_angle_bucket`, только по yaw) в `gates.py`, который в реальный пайплайн отчёта не подключён (см. §1, §12). Ни один из файлов `metrics_face.py`, `metrics_body.py`, `popular_ratios.py` не принимает yaw/pitch/roll как параметр и никак не корректирует измерения на наклон головы. **Собственный докстринг `landmarks.py:8-17` прямо говорит: "sign/axis convention... NOT yet empirically verified".**
- **Roll вообще нигде не проверяется и не используется** — ни в `gates.py`, ни в метриках. Это прямо относится к риску из п.8 ТЗ (см. §9 и §17, Critical #1).
- **Anфас и профиль не совмещаются друг с другом.** Это два полностью независимых прогона через `FaceLandmarkExtractor` на двух разных фото — нет ни одной функции, которая бы сопоставляла landmark-координаты между анфас- и профиль-снимками (разный масштаб фото, разная дистанция до камеры, независимая нормализация). Значения из анфас- и профиль-секций комбинируются только на уровне **итогового текстового отчёта** (обе секции просто идут одна за другой в PDF), не на уровне геометрии.

### Landmark index → anatomical meaning → used where (сводно)

| Группа | Откуда индексы | Anatomical meaning (по коду) | Где используется |
|---|---|---|---|
| `FACE_OVAL_INDICES` | `FACEMESH_FACE_OVAL` | контур лица (лоб-скулы-челюсть-подбородок) | почти везде: symmetry, chin extraction, gonial, golden ratio, thirds, все band-width функции |
| `LEFT/RIGHT_EYE_INDICES` | `FACEMESH_LEFT/RIGHT_EYE` | контур глаза (без иридов) | canthal tilt, eye spacing, hunter eyes, skin-mask exclusion |
| `LIPS_INDICES` | `FACEMESH_LIPS` | внешний+внутренний контур губ, объединены | nasolabial (upper lip), lip ratio, mouth width, E-line, skin-mask exclusion |
| `NOSE_INDICES` | `FACEMESH_NOSE` | область носа | nose_tip, subnasale, nose width |
| `LEFT/RIGHT_EYEBROW_INDICES` | `FACEMESH_LEFT/RIGHT_EYEBROW` | брови | `brow_point` — единственная точка для thirds/midface/fWHR/facial_convexity |

### Конкретные потенциальные ошибки, найденные в коде (не гипотетические — с точными местами)

1. **`facial_convexity_angle` и `nasolabial_angle_estimate` дают РАЗНЫЕ числа для одного и того же subnasale-угла на одном и том же фото** — это не баг, это два разных треугольника (brow-subnasale-chin vs nose_tip-subnasale-upper_lip), но обе метрики независимо помечены как "moderate evidence, orthodontic literature", что визуально в PDF выглядит как две одинаково авторитетные клинические цифры, хотя `facial_convexity_angle`'s docstring сам признаёт: реальное клиническое значение "run higher than what this landmark set measures" (`metrics_face.py:274-277`) — т.е. порог в `scoring.py` подогнан под то, что метод физически способен измерить, а не под цитируемую литературу.
2. **`golden_ratio_face` и `midface_ratio`** — band-пороги в `scoring.py:98-114` явно откалиброваны на выводе одного тестового фото (1.20 и 2.08 соответственно), а не на учебных 1.618/1.0. Это прямо написано в комментариях самими разработчиками (то есть мной в этой же сессии) — честно, но означает, что "идеал" **не является идеалом из литературы**, а является "средним по выборке из одного человека" (см. §7).
3. **Измерение полностью в 2D пиксельном пространстве, без учёта z.** Ни одна функция в `metrics_face.py`, `metrics_body.py`, `popular_ratios.py` не читает третью координату (`landmarks_px[..., 2]`) — везде срез `[:, :2]`. Все "углы" (canthal tilt, gonial, nasolabial, facial convexity) — это углы проекции на плоскость фото, не истинные 3D-углы. При любом отклонении головы от идеального анфас/профиля это вносит систематическую ошибку, которая нигде не корректируется.
4. **Ни один landmark point не привязан к расстоянию до камеры.** Все измерения — либо углы (инвариантны к масштабу, но НЕ к перспективе широкоугольной камеры), либо относительные ratio (нормированы на другую длину с того же фото, что снимает чистый масштаб, но не снимает perspective distortion при близкой съёмке широкоугольной фронтальной камерой смартфона — классическая проблема "nose looks bigger up close").

---

## 4. Geometry & measurements — базовые примитивы

Все геометрические примитивы живут в `cv_pipeline/geometry.py` (62 строки) и переиспользуются везде:

- `distance(a, b)` (`geometry.py:18`) — евклидово расстояние в пикселях, **без какой-либо нормализации по умолчанию**. Каждый вызывающий код обязан сам делить на что-то (ширину лица, длину другого отрезка), чтобы получить масштабируемую величину. Функции типа `face_shape_band_points` возвращают **сырые пиксельные ширины** (`ForeheadWidth: 800 px` в реальном прогоне отчёта) — они масштабо-зависимы и никогда не должны сравниваться между разными фото/пользователями напрямую; в текущем коде они используются только как промежуточные величины внутри одного и того же фото (числитель/знаменатель одного ratio), так что баг не проявляется в текущем использовании, но сами по себе эти raw px-значения **бессмысленны как самостоятельная метрика**, если кто-то в будущем начнёт сравнивать их между пользователями.
- `angle_at_vertex(a, vertex, b)` (`geometry.py:28`) — классический `acos(dot/norms)`, диапазон [0°, 180°], `raise ValueError` на нулевом векторе. Используется напрямую в `metrics_face.gonial_angle_estimate`, `nasolabial_angle_estimate`, `facial_convexity_angle` (там формулы продублированы вручную через `np.dot`/`np.arccos`, а не через вызов `angle_at_vertex` — **фактическое дублирование одной и той же формулы минимум в 4 местах**, см. §18).
- `angle_to_horizontal(a, b)` (`geometry.py:40`) — signed angle через `atan2`. **Формально существует, но canthal_tilt/shoulder_tilt/pelvic_tilt/CVA НЕ используют её** — они реализуют собственный inline `atan2(dy, abs(dx))` с ручной обработкой знака (см. докстринг `metrics_face.py:107-115`, где явно объяснено, что naive `angle_to_horizontal` даёт баг на ~180° из-за разного знака dx слева/справа — этот баг был найден на реальном фото и исправлен явным `abs(dx)`). Т.е. `angle_to_horizontal` в файле есть, но реально нигде для tilt-метрик не вызывается — почти мёртвая функция вне тестов.
- `ratio(numerator, denominator)` (`geometry.py:50`) — простое деление с `raise` на ноль. **Не используется нигде в `metrics_face.py`/`metrics_body.py`/`popular_ratios.py`** — везде инлайновое `a / b`. Ещё одна почти мёртвая функция.
- `midpoint`, `mirror_x` — используются в `metrics_body.leg_to_torso_ratio` и нигде для лица.

### Разбор конкретных `calculate_x()`

**`gonial_angle_estimate` (`metrics_face.py:158-179`)**
1. Вход: 468 landmark'ов лица (используется только face oval подмножество).
2. Что делает: находит chin (max-y oval point), затем на нужной стороне (`side_mask` = oval x > midline или < midline) ищет "gonion" как **самую широкую точку нижней половины** (max расстояние от midline среди точек с y > 50% высоты oval), и "ramus_ref" как точку **той же стороны**, ближайшую по y к уровню "глаз" (35% высоты сверху).
3. Формула: угол в вершине gonion между векторами (ramus_ref−gonion) и (chin−gonion).
4. Почему это должно что-то значить: пытается геометрически сымитировать классический гониальный угол (мыщелок-угол-подбородок), не имея реальных точек ramus/gonion в модели MediaPipe (их там физически нет — face mesh описывает только видимый контур мягких тканей, не костные ориентиры).
5. Когда ломается: (a) на анфас-фото — подтверждено в докстринге и в реальном прогоне (§ниже, дало 138-139° вместо 85-100° на профиле того же лица — разница объясняется проекцией, не ошибкой, но обе цифры "выглядят как измерение", хотя только профильная валидна); (b) при бороде — контур скрыт волосами, поэтому в `compute_face_metrics` эта метрика подавляется (`metrics_face.py:395-396`), но подавление работает **только для front-вызова внутри `compute_face_metrics`** — при прямом вызове `gonial_angle_estimate()` из `generate_sample_report.py:158-159` подавление реализовано ОТДЕЛЬНО через `if show_gonial` в скрипте-оркестраторе, то есть логика "не показывать при бороде" продублирована в двух местах с разными путями кода (см. §18).

**`facial_symmetry_asymmetry_score` (`metrics_face.py:42-71`)**
1. Вход: ВСЕ landmark-точки (не подмножество).
2. Что делает: зеркалит всё облако точек по вертикальной оси `x = mean(oval_x)`, для каждой зеркальной точки ищет ближайшую оригинальную (nearest-neighbor, полный `N×N` перебор через broadcasting), усредняет расстояния, делит на ширину лица.
3. Формула: `mean(min_j ||orig_i - mirror_j||) / face_width`.
4. Почему имеет смысл: если лицо истинно симметрично и снято строго анфас, зеркальное облако почти совпадает с оригинальным → расстояние ≈ 0.
5. Когда ломается: **любой roll или yaw** — задокументировано самими разработчиками в докстринге (`metrics_face.py:51-56`, "profile shot scored 0.11 vs 0.02-0.04 front" на реальном фото) — то есть баг из п.8 ТЗ ("человек повернул голову → landmarks сместились → система считает это асимметрией") **подтверждён на реальных данных для yaw**. Для **roll (наклон головы вбок)** отдельного теста нет вовсе, но математически эффект тот же или хуже: mirror-ось строится по `x`, то есть остаётся строго вертикальной в кадре независимо от реального наклона головы — если голова наклонена на 5-10° вбок, "вертикальная" ось зеркалирования уже не совпадает с истинной сагиттальной плоскостью лица, и метрика зафиксирует ложную асимметрию. Это НЕ проверено ни тестом, ни на реальном фото — **вывод по коду, не по эксперименту.**

**`canthal_tilt_degrees` (`metrics_face.py:100-122`)** — разобран подробно самими авторами в докстринге: изначальная наивная формула через `angle_to_horizontal` давала ~178° вместо ~2° из-за того, что "inner→outer" направлен в противоположные стороны по x для левого/правого глаза; исправлено через `abs(dx)`. Это реальный найденный-и-исправленный баг (задокументирован, не текущая проблема), но иллюстрирует общий паттерн: **синтетические юнит-тесты не поймали баг, поймало только реальное фото** (см. §19).

---

## 5. PSL / looksmaxxing логика — категории по факту кода

Реальные категории (не придуманные) — это ровно секции PDF, которые строит `scripts/generate_sample_report.py`:

| Категория (реальная, из кода) | Метрики внутри | Источник "идеала" |
|---|---|---|
| **Лицо — анфас** (`build_face_front_section`) | symmetry, canthal tilt, skin, golden ratio, thirds/midface/fWHR, eye spacing, nose/mouth, jaw/face width, lip ratio, (+не в score: hunter eyes, forehead/cheek/jaw px) | смесь: 3 метрики с реальной литературой (symmetry, canthal, skin), остальное 8 — folklore-таргеты, половина из них подогнана под вывод одного тестового фото, а не под источник |
| **Лицо — профиль** (`build_face_profile_section`) | nasolabial angle, gonial angle, facial convexity, philtrum, chin height, lower face, (E-line — не в score) | nasolabial/gonial — из литературы (см. dossier), facial convexity — калибровано под метод, philtrum/chin_height/lower_face — полностью придуманные бэнды без единого указанного источника (см. §7) |
| **Тело** (`build_body_section`) | shoulder/hip ratio, shoulder tilt, pelvic tilt, arm symmetry, forearm/upperarm ratio, (leg/torso — НЕ в score, нет score-функции вообще) | shoulder/hip band откалиброван под вывод тестового фото (1.5-2.0, не 1.618); tilt-бэнды (-1°,+1°) — не указан источник; forearm/upperarm 0.9-1.1 — не указан источник |
| **Осанка** (`build_posture_section`) | CVA, standing lean angle, knee plumb offset | CVA — реальный физиотерапевтический порог (~50°/75°) с честной оговоркой в докстринге про неклиничность фото-метода; lean angle/knee offset бэнды — не указан источник |

**"Идеал = одно число" vs диапазон:** система в целом **использует диапазоны** (`_band_score(value, low, high, falloff)`, `scoring.py:35-41`), не единственное число — это правильный дизайн-паттерн (100 в любой точке `[low, high]`, дальше линейный спад). Формальных "single ideal number" не найдено ни в одной score-функции. Но сами диапазоны в 15+ случаях (см. §7) не имеют указанного источника ("центр диапазона взят из вывода на n=1 фото" — это не диапазон из исследования, это диапазон вокруг случайного наблюдения).

---

## 6. Scoring system — полная математика

### Уровень 1: raw measurement → raw ratio/angle
Один вызов геометрической функции, см. §2/§4.

### Уровень 2: raw value → score 0-100
Два шаблона на выбор, оба в `scoring.py`:
```
_linear_score(value, worst, best) = clip( (value-worst)/(best-worst) * 100, 0, 100 )   # линейный, монотонный
_band_score(value, low, high, falloff) = 100                         если low <= value <= high
                                        = 100*(1 - dist/falloff)      иначе, clip к 0
```
Оба **клиппятся на [0,100]** — экстремальные значения не дают отрицательный или >100 score (clipping есть, outlier handling за пределами clipping — нет; т.е. один экстремальный выброс просто "давит в ноль", не отбрасывается и не даёт предупреждения "аномальное значение").

### Уровень 3: sub-scores → секционный score
```python
# scoring.py:185-191
total_weight   = Σ EVIDENCE_WEIGHTS[tier_i]
weighted_sum   = Σ EVIDENCE_WEIGHTS[tier_i] * score_i
section_score  = weighted_sum / total_weight
```
`EVIDENCE_WEIGHTS = {"strong": 1.0, "moderate": 0.7, "weak": 0.3, "folklore": 0.15}` (`scoring.py:23`).

Это простое **взвешенное среднее**, не сумма — поэтому у секции с 11 метриками (анфас) и у секции с 3 метриками (осанка) итоговый score живёт в одном и том же диапазоне [0,100], без "разбавления" количеством метрик. Формально это нормально, но означает, что **вес одной метрики внутри секции сильно зависит от того, сколько ещё метрик в неё попало** — в анфас-секции 8 из 11 метрик имеют tier folklore (0.15 каждая), 1 moderate (0.7), 1 strong (1.0), 1 weak (0.3); суммарный вес folklore-блока = 8×0.15=1.2, что **больше**, чем вес единственной strong-метрики (1.0) и почти вдвое больше, чем единственная moderate (0.7). То есть содержательно "ненаучные" метрики как ГРУППА перевешивают единственную научно обоснованную метрику (однородность кожи) в секции "анфас", даже с индивидуальным весом в 7 раз меньше.

### Уровень 4: overall score
```python
# generate_sample_report.py:311-319
overall = mean(headline_score for each of 4 sections if not None)
```
**Простое (невзвешенное) среднее 4 секций.** Секция "Осанка" с 1-3 метриками влияет на итог ровно так же, как секция "Анфас" с 11-14 метриками. Секции, где часть данных отсутствует (например, `standing_lean`/`knee_offset` не измерены из-за кадрирования), просто пересчитывают взвешенное среднее по оставшимся метрикам этой секции — секция не штрафуется и не помечается как "менее полная" на уровне итогового числа.

### Проверка вопросов из ТЗ (§6 запроса)

- **Некорректное сложение разных шкал?** Нет — все метрики проходят через `score_*` в [0,100] до усреднения, шкалы приведены единообразно.
- **Двойной учёт одной характеристики?** Да — не через прямое повторение одного и того же `SubScore`, а через **общий raw-landmark, скармливаемый в несколько разных ratio-формул** (chin, subnasale, nose_tip, cheekbone-width — см. полную dependency map в §18). Формальной дедупликации нет.
- **Коррелирующие параметры с чрезмерным суммарным весом?** Да, см. §18 — например, `cheekbone_width` входит в 3 разных folklore sub-score (midface, fWHR, jaw_face) внутри одной секции.
- **Параметры, которые почти не влияют?** Weak-tier метрики (симметрия лица, симметрия рук, px-ширины) весят 0.3 или не входят вовсе.
- **Параметры, которые доминируют?** Skin homogeneity (единственная strong, вес 1.0) в анфас-секции — но как показано выше, даже она не доминирует над агрегированной группой из 8 folklore-метрик.
- **Normalization создаёт искусственное преимущество?** Да, косвенно: часть "идеальных" бэндов подогнана так, чтобы РЕАЛЬНОЕ тестовое фото получало высокий/100 score (см. §7) — это не жульничество в смысле подгонки под конкретного пользователя, но означает, что калибровка НЕ независима от единственного доступного тестового фото.
- **Clipping есть.** Outlier handling (например, IQR/z-score отсечение аномальных landmark-выбросов) — **отсутствует полностью**.
- **Missing measurements:** обрабатываются через `try/except ValueError → None` (паттерн `_safe()` в `metrics_body.py:287-291`, `metrics_face.py` — нет: там нет `_safe`, ошибки распространяются наверх, см. §17 Critical #2) и последующую фильтрацию `if metrics.X is not None` перед добавлением `SubScore`. Секция просто использует меньше метрик — никакого штрафа "за неполноту" нет.

---

## 7. Ideal values / thresholds — откуда что взято

Полная выборка всех порогов из `scoring.py` с указанием источника **как написано в самом коде** (не додумано):

| Метрика | low–high | Источник в коде | Оценка источника |
|---|---|---|---|
| `score_symmetry` | 0–0.15 | "Provisional band" (`scoring.py:61`) | источник не указан — произвольная заглушка |
| `score_canthal_tilt` | 4–12° | "Target ~8 deg" (`scoring.py:69`) | источник не указан для конкретных чисел (сам факт "положительный тилt предпочтителен" — из dossier/Ing 2007, но диапазон 4-12° — не процитирован) |
| `score_gonial_angle` | 125–135° (ideal=130) | dossier sec.1, "male-oriented citation" (`scoring.py:75-76`) | реальная литературная цитата (см. `docs/01_research_dossier.md`), но female-диапазон (122-135) намеренно упрощён до единого таргета |
| `score_nasolabial_angle` | 90–120° | dossier addendum (`scoring.py:82`) | реальная литературная цитата |
| `score_craniovertebral_angle` | 45→0, 75→100 | dossier sec.2, "~50 deg... FHP threshold" (`scoring.py:93-94`) | частично из литературы (50°), верхняя граница 75° — не процитирована |
| `score_golden_ratio_face` | 1.05–1.35 | **"centered on what THIS measurement method actually produces on a real photo (1.20)"** (`scoring.py:99-104`) | **источник = вывод одного тестового фото, явно НЕ 1.618** |
| `score_facial_thirds` | 0.85–1.15 | без комментария | источник не указан |
| `score_midface_ratio` | 1.8–2.3 | **"centered on a real-photo sanity value (2.08)"** (`scoring.py:112-114`) | источник = один тестовый прогон |
| `score_fwhr` | 1.7–2.2 | без комментария (докстринг в `popular_ratios.py:90` говорит "commonly cited average ~1.9-2.0", источник не процитирован) | источник не указан |
| `score_eye_spacing` | 0.85–1.15 | без комментария | источник не указан |
| `score_nose_mouth_ratio` | 1.4–1.7 | без комментария | источник не указан |
| `score_jaw_to_face_width` | 0.72–0.88 | без комментария (докстринг `popular_ratios.py:152` "Popular target: ~0.75-0.85" — не процитирован) | источник не указан |
| `score_lip_ratio` | 1.4–1.8 | без комментария ("~1.6 golden ratio lips" — популярная культура, не исследование) | источник не указан |
| `score_facial_convexity` | 115–150° | **"centered on a real-photo sanity value (132.7 deg)"** (`scoring.py:138-140`) | источник = один тестовый прогон |
| `score_philtrum_ratio` | 0.03–0.09 | без комментария | источник не указан |
| `score_chin_height_ratio` | 0.35–0.55 | без комментария | источник не указан |
| `score_lower_face_ratio` | 0.75–0.95 | без комментария | источник не указан |
| `score_arm_symmetry` | linear 0–0.15 | без комментария | источник не указан |
| `score_forearm_to_upperarm` | 0.9–1.1 | без комментария ("no clinical target" — `metrics_body.py:214-215`) | источник намеренно не заявлен как научный |
| `score_standing_lean_angle` | -5–5° | без комментария | источник не указан |
| `score_knee_plumb_offset` | -0.05–0.05 | без комментария | источник не указан |
| `score_shoulder_to_hip` | 1.5–2.0 | **"centered on a real-photo sanity value (~1.79)... NOT the textbook 1.618"** (`scoring.py:172-175`) | источник = один тестовый прогон |
| `score_tilt_symmetry` (shoulder/pelvic) | -1–1° | без комментария | источник не указан |

**Итог по §7:** из 23 score-функций **5 явно и честно откалиброваны под единственное тестовое фото** (комментарии в коде это прямо признают), **13 не имеют вообще никакого указанного источника** (ни литература, ни калибровка — просто число), и только **4** (`gonial`, `nasolabial`, `craniovertebral` частично, `canthal_tilt` частично) опираются на процитированную литературу из `docs/01_research_dossier.md`. Это ключевой системный риск: **чувствительность score к этим порогам не проверялась** — нет ни одного теста, который бы показал, как сильно меняется итоговый балл при сдвиге границы band на ±10%.

---

## 8. Symmetry — детальный разбор (см. также §4)

- Сравниваемые точки: **все** landmark'ы (не подмножество, `metrics_face.py:59` — `mirrored = landmarks_px.copy()`).
- Ось: вертикальная линия `x = mean(FACE_OVAL_INDICES.x)` (`symmetry_midline_x`, `metrics_face.py:78-82`) — **не MediaPipe-специфичная "средняя линия лица" по анатомическим точкам (нос-межбровье-подбородок), а среднее x по всему контуру овала**. Это иной, более грубый способ построения оси, чем классический "через переносицу и кончик подбородка".
- Коррекция наклона головы: **отсутствует.** Ось всегда строго вертикальна в системе координат кадра, никогда не наклоняется вместе с головой.
- Как считается deviation: nearest-neighbor расстояние от каждой зеркальной точки до ближайшей оригинальной, усреднённое по всем точкам, нормированное на ширину лица.
- Deviation → score: `_linear_score(value, worst=0.15, best=0.0)` — прямая линейная шкала, без объяснения, почему именно 0.15 — "плохо".
- **Ошибка из ТЗ ("повернул голову → считает асимметрией") подтверждена фактически, на реальных данных**, самими авторами кода: `metrics_face.py:51-56` прямым текстом — "profile shot (yaw=63°) scored 0.11 vs. 0.02-0.04 for front/three-quarter... not because the face is more asymmetric, but because a profile view only shows one side". Это задокументированная, не гипотетическая проблема. Для **малых** yaw (в пределах "front"-бакета, до 15°) и для **любого roll** отдельного теста/измерения не проводилось — риск тот же по построению формулы, но эмпирически не подтверждён/не опровергнут (не хватает данных: нужно фото того же человека с контролируемым roll 5-10° при неизменном истинном лице).

---

## 9. Profile analysis

Реализовано в `build_face_profile_section` (`generate_sample_report.py:148-199`) + функции `metrics_face.py`/`popular_ratios.py`, помеченные "PROFILE only" в докстрингах.

Что реально определяется по profile-фото:
- Носогубный угол (`nasolabial_angle_estimate`)
- Гониальный угол (`gonial_angle_estimate`, вызван на profile-landmarks)
- E-line / профиль губ (`e_line_lip_offsets`)
- Выпуклость профиля (`facial_convexity_angle`)
- Филтрум, высота подбородка, нижняя треть лица (`philtrum_ratio`, `chin_height_ratio`, `lower_face_ratio`)

Что НЕ реализовано (несмотря на то, что упомянуто в запросе аудита и типично для профильного анализа): forehead projection как отдельная метрика (только косвенно через `facial_convexity_angle`, где "brow" — это одна усреднённая точка, не отдельная "проекция лба"), nasofacial angle (отдельно от nasolabial/facial convexity), mentolabial angle, cervicomental angle (угол шея-подбородок) — не реализованы вообще, ни как функция, ни как заглушка.

**Как определяется silhouette/contour:** НИКАК в смысле explicit contour extraction (нет edge-detection/сегментации силуэта). Всё построено на тех же 468 landmark-точках лица, что и для анфас — просто на profile-фото многие из них физически коллапсируют в одну проекцию (левая и правая половины лица накладываются друг на друга в 2D), и extremum-функции (nose_tip по протрузии, chin по max-y) продолжают работать, потому что они не зависят от "какая это сторона", а ищут глобальный экстремум по всему облаку точек.

**Где система может путать кожу с волосами/фоном:** нет отдельной проверки. `chin` — это max-y точка face oval; если у пользователя есть борода, MediaPipe вероятно (не проверено кодом или тестом, только предположение в докстрингах, см. `facial_hair.py:1-14`) размещает контур по видимому краю бороды, а не по кости — то есть "подбородок" в терминах кода — это **видимая нижняя граница объекта**, не анатомическая структура. Аналогично лоб определяется как **самая верхняя видимая точка face oval**, что зависит от того, насколько чёлка/волосы перекрывают лоб — прямо признано в `popular_ratios.py`/`scoring.py` комментариях ("MediaPipe doesn't reach true hairline through hair", `scoring.py:100`).

**Как определяется край носа/подбородок/лоб/jawline — сводно:**
- Нос: extremum по x-протрузии внутри NOSE_INDICES (только устойчиво работает при значимом yaw — на анфас даёт шум).
- Подбородок: extremum по y внутри FACE_OVAL_INDICES (одна и та же логика на анфас и профиль).
- Лоб (только как единая "brow" точка, не полноценная граница): extremum по y внутри объединённых eyebrow-групп — **это точка БРОВИ, а не лба или hairline**, используется как прокси для "верхней границы лица" в 4+ формулах (thirds, midface, fWHR, facial convexity). Это существенное упрощение: бровь физически расположена значительно ниже линии роста волос.
- Jawline: extremum-поиск по face oval (см. §2, `gonial_angle_points`).

---

## 10. Body analysis

Полностью в `cv_pipeline/metrics_body.py` + `cv_pipeline/pose.py`. Модель: **MediaPipe Pose Landmarker, Tasks API**, 33 keypoints (`pose.py:20-35`, официальные имена из `mp.solutions.pose.PoseLandmark`).

Изображения: `body_front.jpg` (для `compute_body_metrics_from_front`) и `body_side.jpg` (для `compute_posture_from_side`); `body_back.jpg` существует как тестовый файл (`test_photos/body_back.jpg`), но **нигде не используется в реальном пайплайне** (`generate_sample_report.py` его не читает, только `body_front.jpg`/`body_side.jpg`; `body_back` фигурирует только в `docs/02_implementation_plan.md` как found-during-testing пример несостыковки front/back измерений).

Реализовано (не предполагаю — читаю сигнатуры):

| Метрика | Функция | Формула |
|---|---|---|
| Плечи/бёдра (не WHR!) | `shoulder_to_hip_width_ratio` | bideltoid width / hip width, требует видимости всех 4 точек |
| Ноги/торс | `leg_to_torso_ratio` | leg_length/torso_length, midpoint-based, требует ankle |
| Наклон плеч | `shoulder_tilt_degrees` | atan2(dy, |dx|) между плечами |
| Наклон таза | `pelvic_tilt_degrees` | то же для бёдер |
| CVA (осанка) | `craniovertebral_angle_degrees` | плечо-ухо угол от горизонтали |
| Симметрия рук | `arm_length_symmetry` | |L_arm-R_arm| / avg, по цепочке shoulder-elbow-wrist |
| Пропорции руки | `forearm_to_upperarm_ratio` | forearm/upper_arm по одной стороне |
| Наклон тела (отвес) | `standing_lean_angle` | угол плечо-лодыжка от вертикали |
| Положение колена | `knee_plumb_offset` | перпендикулярное отклонение колена от линии бедро-лодыжка / длина ноги |

**НЕ реализовано** (несмотря на то, что типично для body-анализа и упомянуто в запросе): waist measurement (**в принципе невозможно** текущими средствами — у MediaPipe Pose физически нет точки талии, это прямо и честно написано в докстринге `metrics_body.py:3-12`), waist-to-hip ratio (следствие предыдущего), body fat estimation (сознательно не реализовано, есть явный комментарий в отчёте о том, почему — `generate_sample_report.py` free_text про npj Digital Medicine), muscle proportions/mass estimation — нет.

**Body score decomposition:**
```
measurements (px, из landmarks)
  → ratios/angles (shoulder_to_hip_width_ratio и т.д.)
  → sub-scores 0-100 (score_* функции)
  → секционный score "Тело" (взвешенное среднее по body-секции)
  → секционный score "Осанка" (отдельная секция, отдельное взвешенное среднее — тело и осанка НЕ объединены в один "final body score", это две раздельные секции с двумя раздельными числами, которые потом усредняются наравне с анфас/профилем в общий score)
```

**Важно:** `leg_to_torso_ratio` вычисляется и **отображается** в PDF-таблице, но **для него нет score-функции в `scoring.py` вообще** (проверено: нет `score_leg_to_torso`). Он никогда не попадает в `sub_scores` в `build_body_section` (`generate_sample_report.py:211-221`) — даже когда данные есть. Метрика полностью декоративна.

---

## 11. Image preprocessing

Буквально весь препроцессинг, который есть в проекте:
```python
image_bgr = cv2.imread(str(path))                          # без флагов, без EXIF-коррекции
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)      # только конвертация цвета перед detection
```
Это **всё**. Grep по всему `cv_pipeline/` и `report/` на `resize|rotate|crop|EXIF|exif|denoise|sharpen|CLAHE|equalize|background` — **ноль совпадений** (кроме `LEFT/RIGHT_...` слов, случайно содержащих букву-подстроку, которые не относятся к делу).

- **Resize/crop:** нет. Фото передаётся в MediaPipe в исходном разрешении.
- **Rotation/orientation/EXIF:** **нет.** `cv2.imread` не читает и не применяет EXIF `Orientation` тег. Для фото, снятых на iPhone в портретном режиме (частый случай, EXIF-повёрнутые), это означает риск получить на входе landmark-детектора физически повёрнутое изображение без предупреждения.
- **Normalization (яркость/контраст):** нет.
- **Face crop:** нет — детектор работает на полном кадре.
- **Background removal/segmentation:** нет нигде.
- **Denoise/sharpen/contrast:** нет.

**Влияет ли качество исходного фото на итоговый score?** Да, причём **бесконтрольно**, потому что единственный существующий гейт качества (`quality.py`) не подключён к пайплайну отчёта (см. §12). То есть плохое освещение/blur/perspective/наклон головы/выражение лица/улыбка/волосы/очки/борода — **всё это напрямую и без предупреждения искажает score**, и единственная существующая защита от бороды (`facial_hair.py`) покрывает только гониальный угол, ничего больше (не влияет на chin-based метрики вроде `chin_height_ratio`, `facial_convexity_angle`, `lower_face_ratio`, которые тоже используют "chin" — потенциально столь же уязвимый landmark).

---

## 12. Input validation

**Есть, но не подключено.** `cv_pipeline/gates.py` (`evaluate_face_upload`) реализует ровно то, что просит ТЗ: face-height-ratio (кадрирование), yaw-based bucket-проверку (front/three_quarter/profile), quality gate (blur/exposure/resolution). Но:

```
grep -rn "gates\|evaluate_face_upload" scripts/ report/    →  0 совпадений
grep -n "check_photo_quality" scripts/generate_sample_report.py  →  0 совпадений
```

Реальный пайплайн отчёта (`generate_sample_report.py`) **не вызывает `gates.py` и не вызывает `check_photo_quality` вообще**. Единственное место, где `gates.py` реально исполняется, — его собственные тесты (`tests/test_gates.py`).

Что это означает практически:
- Нет проверки "одно лицо на фото" (num_faces=1 в extractor просто ограничивает MediaPipe искать один результат, но не проверяет и не сообщает, если на фото несколько лиц — вернётся первое найденное, молча).
- Нет проверки "лицо достаточно большое / по центру" в реальном пайплайне.
- Нет проверки фронтальности/yaw/pitch/roll в реальном пайплайне.
- Нет проверки разрешения/освещения в реальном пайплайне.
- Нет проверки "профиль действительно профиль" (в `gates.py` есть, но не вызывается).
- **Нет проверки на `None` от `extractor.extract()`** — см. §17 Critical.

---

## 13. Визуализации — `report/annotate.py`

Единственный источник визуализаций — `cv2.line`/`cv2.circle`/`cv2.polylines`/`cv2.putText` поверх копии исходного фото (`annotate.py`, 282 строки). Никаких графиков в математическом смысле (matplotlib, radar chart, gauge, heatmap, percentile chart) в проекте **нет вообще** — `grep -rn "matplotlib\|radar\|gauge\|heatmap"` по `cv_pipeline/`, `report/`, `scripts/` даёт ноль совпадений на реальный код (matplotlib присутствует только как транзитивная зависимость mediapipe в `.venv`, не используется приложением).

| Визуализация | Функция | Вход | Что рисует | Формула/reference points |
|---|---|---|---|---|
| Ось симметрии | `annotate_face_photo:98-102` | `symmetry_midline_x` | вертикальная линия во весь рост oval | `x = symmetry_midline_x(...)` — та же функция, что и в scoring (гарантированно совпадает) |
| Канторальный тилt ×2 | `annotate_face_photo:104-110` | `eye_corner_points` | линия inner→outer corner | та же функция, что в scoring |
| Зона кожи | `annotate_face_photo:112-114` | face oval convex hull | контур | `cv2.convexHull` — **не совпадает** с реальной маской в `skin_homogeneity_score`, которая ещё и вычитает glaza/lips hull (`metrics_face.py:307-316`) — то есть нарисованный контур **шире**, чем реальная зона измерения (визуально вводит в заблуждение: линия обводит весь овал, а не "овал минус глаза минус губы") |
| Band-линии (лоб/скулы/челюсть) | `annotate_face_photo:116-120` | `face_shape_band_points` | горизонтальные отрезки | та же функция, что в scoring |
| Золотое сечение (bbox) | `annotate_face_photo:123-126` | `face_length_width_points` | 2 линии (верт+гориз) | та же функция |
| Трети/мидфейс/fWHR | `annotate_face_photo:128-132` | `brow_point`, `subnasale_point` | 2 горизонтальные линии во всю ширину oval | те же функции; **одна пара линий визуализирует 3 разных метрики одновременно** (в подписи маркера так и написано: "Трети лица / мидфейс / fWHR") — пользователь не может понять, какая линия к какому числу относится |
| Глаза врозь | `annotate_face_photo:134-136` | `eye_spacing_points` | линия между inner corners | та же функция |
| Нос/рот | `annotate_face_photo:138-141` | `nose_mouth_points` | 2 отдельные горизонтальные линии | та же функция |
| Губы | `annotate_face_photo:143-145` | `lip_ratio_points` | вертикальная линия top→bottom | та же функция |
| Носогубный угол (profile) | `annotate_profile_photo:163-173` | `nasolabial_angle_points` | 2 линии от subnasale | та же функция; якорь смещён на nose_tip намеренно (задокументированная правка — короткий сегмент прятался под кружком с номером, см. комментарий в коде) |
| Гониальный угол (profile) | `annotate_profile_photo:175-183` | `gonial_angle_points` | 2 линии | та же функция |
| E-line | `annotate_profile_photo:185-192` | `e_line_points` | 1 линия nose→chin + 2 точки | та же функция |
| Выпуклость профиля | `annotate_profile_photo:194-200` | `facial_convexity_points` | 2 линии от subnasale | та же функция |
| Филтрум/подбородок/нижняя треть | `annotate_profile_photo:202-207` | `_profile_face_height` | 1 линия nose→chin | **визуализирует общий height-reference для 3 разных метрик, не саму метрику** — то есть на фото не видно ни филтрум-отрезка, ни chin-height-отрезка отдельно, только общий знаменатель |
| Плечи/таз | `annotate_body_front_photo:220-227` | landmarks напрямую | 2 горизонтальные линии | напрямую из pose landmarks |
| Руки | `annotate_body_front_photo:229-236` | landmarks напрямую | 4 отрезка (обе руки) | напрямую |
| CVA/наклон/колено | `annotate_body_side_photo` | landmarks напрямую | линии+точки, условно по видимости | напрямую |

**Важный вывод по §13:** **линии на фото гарантированно соответствуют тем же самым точкам, что использует scoring** — это архитектурно обеспечено тем, что `annotate.py` импортирует и переиспользует те же самые `*_points()` функции, а не пересчитывает координаты заново. Это сильная сторона (см. §22 "хорошо реализовано"). Проблема не в "рассинхроне линии и цифры", а в том, что (a) несколько разных метрик визуализируются одной и той же парой линий без различения, (b) нарисованный контур "зоны кожи" не совпадает с реальной зоной измерения (шире).

**Масштаб/координатная система:** все линии рисуются в исходном пиксельном пространстве фото (`cv2.line(out, (int(a[0]), int(a[1])), ...)`), затем изображение целиком уменьшается до `MAX_EMBEDDED_DIMENSION=1400px` и пережимается в JPEG quality=85 при вставке в PDF (`pdf_report.py:167-187`) — сами координаты линий не пересчитываются отдельно, они являются частью растрового изображения ДО уменьшения, так что масштабирование не портит их взаимное расположение (просто снижает итоговое разрешение picture, включая линии).

---

## 14. PDF generation

Библиотека: **ReportLab** (НЕ WeasyPrint, который планировался — блокирован отсутствием GTK/Pango на Windows-машине разработки, задокументировано в `pdf_report.py:1-12`). Шрифт: DejaVu Sans, зашит вручную в `report/fonts/` (взят из бандла matplotlib), потому что у стандартных шрифтов ReportLab нет кириллицы (`pdf_report.py:14-17`).

Структура (по факту `build_pdf_report`, `pdf_report.py:295-338`, вызывается из `generate_sample_report.py:339-342`):
1. Заголовок + короткий disclaimer (текст захардкожен, `DISCLAIMER_RU`, `pdf_report.py:78-81`).
2. Секция "Общая оценка" — цветной score-бейдж + таблица из 4 строк (по одной на секцию) + пояснительный текст.
3. Секция "Лицо — анфас" — score-бейдж + фото с маркерами + таблица метрик + текст про форму лица/причёску.
4. Секция "Лицо — профиль" — то же.
5. Секция "Тело" — то же.
6. Секция "Осанка" — то же.
7. Финальный disclaimer (дублирует первый).

Откуда берётся каждый элемент: **всё строится "на лету" в одном прогоне `main()`** (`generate_sample_report.py:289-346`) — нет промежуточного слоя кэша/БД, нет риска "старых данных" в смысле stale cache, потому что кэша нет вообще (каждый запуск скрипта — полный пересчёт всего с нуля из 6 файлов).

Проверка конкретных рисков из ТЗ:
- **Неправильные значения / несоответствие score в коде и в PDF:** структурно исключено на уровне числовых значений — `MetricRow.value` формируется f-string'ом из ТЕХ ЖЕ переменных, что идут в `SubScore` (например, `generate_sample_report.py:104` и `:123` оба используют `fm.skin_homogeneity`). Явного рассинхрона не найдено.
- **Округление слишком рано:** `.1f`/`.2f`/`.3f`/`.0f` форматирование только на этапе рендера строки в `MetricRow`, сами score-расчёты используют полную точность float до этого момента — округление происходит на правильном (последнем) шаге.
1  **Front/profile metrics перепутаны:** явных случаев не найдено — `build_face_front_section`/`build_face_profile_section` читают из разных явно поименованных файлов (`front.jpg`/`profile.jpg`), и функции с суффиксом "profile only" в докстрингах вызываются именно в `build_face_profile_section`. Но! Формальной **программной защиты** от вызова profile-функции на front-landmarks (или наоборот) **нет** — это только дисциплина именования и докстринги, не type-система/runtime assert. Если кто-то в будущем случайно передаст `front_landmarks` в `nasolabial_angle_estimate`, код не откажет явной ошибкой, а тихо посчитает шумное число (см. докстринг `metrics_face.py:237-239`, который сам это признаёт).
- **Overlap/масштабирование/кривые графики:** графиков в математическом смысле нет (см. §13), поэтому "кривых кривых" в буквальном смысле нет; overlap текста в таблице теоретически возможен при очень длинных значениях в узких колонках (`colWidths=[4.3, 2.6, 2.3, 6.2]` см, `pdf_report.py:277`), не проверено на всех возможных длинах текста — визуально проверено только на реальных 6 тестовых фото автором в процессе разработки (не автоматическим тестом).

---

## 15. Telegram pipeline

**Отсутствует полностью.** Нет ни одного файла, реализующего:
1. `/start` и онбординг.
2. Приём фото от пользователя (нет `Bot`/`Dispatcher`/handler-функций).
3. Валидацию загруженного файла (в смысле Telegram — размер, тип).
4. Хранение фото — соответственно, нет ни ответа "где хранятся фотографии" (файлы существующего `test_photos/` — это статичные fixture-файлы разработчика, закоммиченные в репозиторий, не результат пользовательской загрузки).
5. Хранение результатов — нет БД, нет файловой структуры результатов на пользователя.
6. Временных файлов, специфичных для бот-сессии — нет.
7. Обработки ошибок на уровне бота (что при "0 лиц", "2+ лица", "неправильное фото", "повторная загрузка", "profile/front mismatch") — всё это **нужно строить с нуля**, ничего не унаследовано из текущего кода, кроме сырых билдинг-блоков (`gates.py` частично покрывает "неправильное фото"/"неверный ракурс", но не "несколько лиц" и не "повторная загрузка").

**Недостаточно информации:** т.к. Telegram-слоя нет, весь §15 ТЗ ("разбери пользовательский flow") **не может быть выполнен по коду** — ответ по каждому пункту: "не реализовано, файл/модуль отсутствует".

---

## 16. Hardcoded values — полный список

Помимо таблицы в §7 (score-бэнды), остальные хардкод-константы:

| Файл:строка | Значение | Назначение |
|---|---|---|
| `quality.py:52-58` | `min_width=480, min_height=480, blur_threshold=15.0, min_brightness=40.0, max_brightness=220.0, max_overexposed_pct=15.0, max_underexposed_pct=15.0` | пороги гейта качества (не подключён к пайплайну отчёта) |
| `landmarks.py:126` | `front_max=15.0, three_quarter_max=55.0` | пороги бакетизации ракурса по yaw |
| `facial_hair.py:82` | `ratio_threshold=1.6` | порог "есть борода" (edge-density jaw/forehead), откалиброван на 1 фото |
| `gates.py:33-34` | `MIN_FACE_HEIGHT_RATIO=0.12, MAX_FACE_HEIGHT_RATIO=0.85` | допустимая доля лица в кадре, откалибровано на 3 фото |
| `gonial_angle_points` (`metrics_face.py:142,145`) | `0.35`, `0.5` | доли высоты oval для "уровня глаз" и "нижней половины" при поиске gonion |
| `face_shape_band_points` (`face_shape.py:70-72`) | `0.05-0.25, 0.35-0.55, 0.75-0.95` | доли высоты лица для полос лоб/скулы/челюсть |
| `classify_face_shape` (`face_shape.py:110-115`) | `1.5, 1.15, 0.08, 1.1, 1.05, 1.15, 0.9` | пороги эвристической классификации формы лица — докстринг сам называет их "first-pass heuristic... NOT validated" |
| `hunter_eyes_indicator` (`popular_ratios.py:277`) | `tilt>3.0, aspect>2.6` | пороги "hunter eyes" |
| `scoring.py:23` | `EVIDENCE_WEIGHTS = {1.0, 0.7, 0.3, 0.15}` | веса уровней доказательности |
| `pdf_report.py:96-101` | `SCORE_BAND_COLORS` пороги 75/55/35/0 | цветовые пороги итогового балла (совпадают с порогами `verdict_text_ru`, `scoring.py:195-213`, но это два РАЗНЫХ места с одинаковыми числами, продублировано вручную — если один поменять, не поменяв другой, цвет бейджа и текст вердикта разойдутся) |
| `annotate.py:70-76` | `radius=22, font scale=0.9` | визуальные константы маркеров |
| `pdf_report.py:167-168` | `MAX_EMBEDDED_DIMENSION=1400, JPEG_QUALITY=85` | сжатие изображений в PDF |

---

## 17. Проблемы / баги

### CRITICAL

**C1. Roll (наклон головы вбок) не проверяется и не корректируется нигде.**
`landmarks.py:105-123` извлекает roll, но ни `gates.py`, ни `metrics_face.py` его не используют. Ось симметрии всегда строго вертикальна в кадре (§8). При наклоне головы на 5-15° (обычное дело для селфи) `facial_symmetry_asymmetry_score`, `canthal_tilt_degrees` и все "tilt"-метрики тела получат систематическое смещение, которое пользователь не может ни увидеть, ни исправить (нет предупреждения). *Потенциальное исправление (не выполнено): выравнивать landmarks поворотом на -roll перед измерением, либо жёстко отклонять фото с |roll| выше порога в gates.py и реально подключить gates.py к пайплайну.*

**C2. `gates.py`/`quality.py` не подключены к реальному пайплайну отчёта.**
Подтверждено grep'ом (§12). Итог: score считается на любом фото, включая нечёткое, тёмное, с неверным ракурсом, с несколькими лицами — без единого предупреждения пользователю. *Исправление: вызывать `evaluate_face_upload` перед каждым `extractor.extract()` в оркестраторе, останавливать пайплайн на `passed=False`.*

**C3. `extractor.extract()` может вернуть `None`, вызывающий код падает необработанным `AttributeError`.**
`generate_sample_report.py:293-294`: `front_result = extractor.extract(front_rgb); front_landmarks = front_result.pixel_coords()` — нет `if front_result is None`. То же в `build_face_front_section`, `build_face_profile_section`, `build_body_section`, `build_posture_section`. Любое фото без детектируемого лица/позы уронит весь скрипт с трейсбеком, а не даст пользователю понятную ошибку.

**C4. `averageness` (единственная "strong evidence" метрика с внешней калибровкой) — полностью нерабочая заглушка.**
`FaceMetrics.averageness` всегда `None` (§2, §17-C4), потому что `population_mean_px` никогда не передаётся. Заявлено в докстринге модуля как реализованная strong-метрика — по факту не работает и не отображается.

**C5. Документация scoring.py прямо противоречит его же коду.**
`scoring.py:15-17`: "Folklore-tier metrics... are deliberately EXCLUDED from the composite". Фактически `EVIDENCE_WEIGHTS` (строка 23) включает `"folklore": 0.15`, и `compute_composite_score` (строки 185-191) не фильтрует по tier вообще — folklore-метрики составляют **8 из 11** sub-score в секции "Лицо — анфас" и реально формируют итоговый балл. Это не мелочь: если будущий разработчик прочитает докстринг и понадеется на "folklore не влияет на score" — он ошибётся в оценке того, что видит пользователь.

### HIGH

**H1. Нет EXIF-ориентации.** `cv2.imread` без коррекции поворота — портретные фото с некоторых телефонов могут прийти повёрнутыми на 90°/270°, что либо сорвёт детекцию лица, либо (хуже) даст landmarks в развёрнутой системе координат без явной ошибки.

**H2. Дублирование вычисления бороды.** `facial_hair_likely()` вызывается дважды с одинаковыми входными данными: один раз внутри `compute_face_metrics` (`metrics_face.py:386`), второй раз напрямую в `generate_sample_report.py:299`. Результат первого вызова (`FaceMetrics.facial_hair_detected/edge_ratio`) нигде не читается (см. C4-подобный кейс ниже, "мёртвые поля").

**H3. `FaceMetrics.gonial_angle_left/right` — вычисляется, но никогда не читается.**
Подтверждено grep'ом (§ спереди): `generate_sample_report.py` читает из `fm` только `symmetry_asymmetry`, `canthal_tilt_left/right`, `skin_homogeneity`. Поля `gonial_angle_left/right` (посчитаны на FRONT-landmarks внутри `compute_face_metrics`, что само по себе устаревший/неверный ракурс для этой метрики, см. C-подобный риск) вычисляются впустую на каждом прогоне и отбрасываются.

**H4. "chin" (extremum face-oval по max-y) — самый перегруженный landmark в системе, единая точка отказа.**
Используется независимо (без переиспользования общей функции — см. §18) минимум в 8 разных метриках между анфас- и профиль-секциями: `gonial_angle_points` (×2 стороны), `facial_convexity_points`, `e_line_points`, `_profile_face_height` (→philtrum, chin_height, lower_face), `golden_ratio_face`/`facial_thirds` (front). Если MediaPipe на конкретном фото размещает эту точку на 5-10px не там (борода, тень, лёгкий поворот) — ошибка коррелированно протекает в 6-8 разных чисел отчёта одновременно, каждое из которых визуально выглядит как независимое измерение.

**H5. `leg_to_torso_ratio` и `hunter_eyes_indicator` вычисляются и показываются в PDF, но не входят в score.**
Для `leg_to_torso_ratio` вообще нет `score_`-функции. Для `hunter_eyes_indicator` функция есть в scoring возможностях, но вызов просто не добавлен в список `sub_scores`. С точки зрения пользователя это выглядит как полноценная измеренная метрика наравне с остальными — по факту она декоративна.

**H6. Двойное дублирование score-порогов для цвета/вердикта.** `pdf_report.py:96-101` (`SCORE_BAND_COLORS`) и `scoring.py:195-213` (`verdict_text_ru`) независимо хардкодят одни и те же пороги 75/55/35. Изменение одного без другого рассинхронизирует цвет бейджа и текст под ним.

### MEDIUM

**M1. Формула `angle_at_vertex`/`np.arccos(dot/norms)` продублирована вручную минимум в 4 местах** (`gonial_angle_estimate`, `nasolabial_angle_estimate`, `facial_convexity_angle`, плюс генерическая в `geometry.py`) вместо переиспользования `geometry.angle_at_vertex`. Не баг сейчас (реализации идентичны), но риск рассинхрона при будущих правках.

**M2. `angle_to_horizontal` и `ratio` из `geometry.py` практически мёртвый код** — не используются нигде в metrics-файлах (только в тестах), потому что реальные tilt-метрики требуют кастомной обработки знака (см. §4) и это привело к тому, что общая "универсальная" функция осталась неиспользуемой.

**M3. `chin_height_ratio`/`philtrum_ratio`/`lower_face_ratio` — три метрики без единого указанного источника диапазона** (§7), при этом визуально в PDF помечены как полноценные "trend"-метрики наравне с более обоснованными.

**M4. `requirements.txt` не отражает фактические зависимости** (§1) — `reportlab`, `pypdf`, `Pillow` как прямая зависимость, `pymupdf` (использовался для рендер-превью при разработке) отсутствуют в файле. Чистая установка окружения не воспроизводима.

**M5. Нет типовой/runtime защиты от передачи front-landmarks в profile-only функции и наоборот** (см. §14) — только докстринги.

**M6. `test_photos/body_back.jpg` существует, но не используется в реальном пайплайне** — мёртвый fixture-файл (или недоделанная фича сравнения front/back, см. `docs/02_implementation_plan.md`, где как раз этот файл использовался для демонстрации нестабильности `shoulder_to_hip_ratio` между ракурсами).

### LOW

**L1. Визуализация "трети/мидфейс/fWHR" и "филтрум/подбородок/нижняя треть" рисует ОДНУ пару линий на 3 разные метрики** (§13) — не даёт пользователю понять, какая линия к какому числу относится.

**L2. Контур "зона оценки кожи" на визуализации (весь oval hull) не совпадает с реальной зоной измерения (oval минус глаза минус губы)** — см. §13.

**L3. `PointLike` type alias в `geometry.py:11` — строка, а не настоящий type alias** (`PointLike = "np.ndarray | tuple | list"`), нигде не используется как аннотация типа. Мёртвый артефакт.

**L4. Нет docstring/комментария, фиксирующего точное число landmarks (468 vs 478)** — неявная зависимость от версии модели/опций.

---

## 18. Metric dependency map (двойной учёт)

```
RAW LANDMARK POINT                 →  METRICS, КУДА ВХОДИТ                                      →  SECTION SCORE
─────────────────────────────────────────────────────────────────────────────────────────────────────────────
chin (face-oval max-y)             →  gonial_angle (L,R) [profile]                               →  Профиль
                                    →  facial_convexity_angle [profile]                            →  Профиль
                                    →  e_line_lip_offsets (через chin) [profile]                   →  Профиль (не в score, см. H5-подобно)
                                    →  philtrum/chin_height/lower_face (через _profile_face_height) →  Профиль ×3
                                    →  golden_ratio_face (bottom extremum) [front]                  →  Анфас
                                    →  facial_thirds_ratio [front]                                  →  Анфас
                                    ИТОГО: 1 точка влияет минимум на 6 sub-score из 2 разных секций

subnasale (NOSE max-y)             →  nasolabial_angle_estimate [profile]                          →  Профиль
                                    →  facial_convexity_angle [profile]                             →  Профиль
                                    →  facial_thirds_ratio, midface_ratio [front]                   →  Анфас ×2
                                    →  philtrum_ratio, lower_face_ratio [profile]                    →  Профиль ×2
                                    ИТОГО: 1 точка → 6 sub-score

nose_tip (NOSE протрузия-extremum) →  nasolabial_angle, e_line, philtrum/chin_height/lower_face (через _profile_face_height деноминатор) →  Профиль, минимум 5 формул

cheekbone_width (band extremum)    →  midface_ratio, fwhr, jaw_to_face_width_ratio [front]          →  Анфас ×3 (все folklore, суммарный вес 0.45 из одного измерения ширины)

brow_point (eyebrow min-y)         →  facial_thirds_ratio, midface_ratio, fwhr [front]               →  Анфас ×3
                                    →  facial_convexity_angle [profile]                              →  Профиль

canthal_tilt_left/right            →  "canthal" sub-score [front]                                    →  Анфас
                                    →  hunter_eyes_indicator (не в score, но использует те же числа)  →  (декоративно)

eye_corner_points                  →  canthal_tilt (оба) [front]                                     →  Анфас
                                    →  eye_spacing_ratio [front]                                       →  Анфас
```

Самый концентрированный риск — **`chin` и `subnasale`**: это два extremum-based landmark'а (не по индексу, а по геометрическому поиску), каждый из которых определяет исход 6 разных чисел в отчёте. Если извлечение этой одной точки шумит (плохой свет, лёгкая борода, поворот на пару градусов) — это не проявится как "одна метрика ошиблась", а как "6 метрик одновременно чуть сдвинулись в одну сторону", что для пользователя выглядит как согласованное, убедительное, но иллюзорное подтверждение.

---

## 19. Robustness

**Тестов на устойчивость к малым изменениям фото — нет ни одного.** Все 94 теста (`tests/*.py`) делятся на:
1. Юнит-тесты геометрии на **синтетических, вручную заданных координатах** (не реальные landmark-облака) — проверяют, что формула математически верна для контрольного примера, не проверяют устойчивость к шуму/пертурбации.
2. `tests/test_gates.py::TestRealPhotos` (4 теста) — единственные тесты на реальных фото, но проверяют только "правильный/неправильный ракурс", не численную стабильность метрик.

Ни один тест не проверяет: сдвиг лица на N px, изменение crop/масштаба, поворот на несколько градусов, изменение освещения, изменение выражения лица — **при этом все эти сценарии явно названы риском в докстрингах самого кода** (например, `metrics_face.py:51-56` про yaw), т.е. разработчики знают о проблеме, но не формализовали её тестом с реальными вариациями одного и того же лица.

Что можно сказать по самому коду о теоретической устойчивости:
- **Ratio-метрики (все `*_ratio` в `popular_ratios.py`)** инвариантны к равномерному масштабированию (crop/zoom), т.к. это отношение двух длин с одного фото.
- **Angle-метрики** инвариантны к масштабу по построению (угол не зависит от zoom), но **не инвариантны к roll/yaw/perspective** (см. §3, §8).
- **`facial_symmetry_asymmetry_score`** явно НЕ устойчива к yaw (подтверждено на реальных данных) и, по всей вероятности, не устойчива к roll (не проверено).
- **Extremum-based point selection** (§3) теоретически может "перескакивать" между соседними вершинами при малых изменениях позы — не проверено количественно.

---

## 20. Current System Specification

```
INPUT
  cv2.imread(path)                                              — жёстко заданный путь, нет приёма извне
↓
IMAGE VALIDATION
  ОТСУТСТВУЕТ в реальном пайплайне (gates.py существует, не подключён)
↓
FACE DETECTION
  cv_pipeline/landmarks.py:75  FaceLandmarkExtractor.extract()   — MediaPipe Tasks API, num_faces=1
  cv_pipeline/pose.py:67       PoseLandmarkExtractor.extract()   — MediaPipe Tasks API, num_poses=1
↓
LANDMARK EXTRACTION
  468/478 точек лица (не зафиксировано какая именно), 33 точки тела (x,y,z[,visibility])
  Координаты: только normalized→pixel, БЕЗ alignment/3D/perspective correction
↓
GEOMETRIC MEASUREMENTS
  cv_pipeline/geometry.py                                        — distance/angle_at_vertex/ratio примитивы
  extremum-поиск anatomical points внутри landmark-групп (nose_tip, subnasale, chin, brow, eye corners...)
↓
FACIAL / BODY METRICS
  cv_pipeline/metrics_face.py, metrics_body.py, popular_ratios.py, face_shape.py, facial_hair.py
↓
PSL METRICS (folklore tier)
  cv_pipeline/popular_ratios.py                                  — 12+ ratio/angle функций, evidence="folklore"
↓
INDIVIDUAL SCORES (0-100)
  cv_pipeline/scoring.py  score_*()                               — _linear_score / _band_score, clip[0,100]
↓
CATEGORY (SECTION) SCORES
  scripts/generate_sample_report.py  _section_score() × 4          — взвешенное среднее внутри секции
↓
OVERALL SCORE
  scripts/generate_sample_report.py:311-319                        — простое среднее 4 секционных score
↓
RECOMMENDATIONS
  ЖЁСТКО ЗАШИТЫЙ текст в MetricRow(...) и HAIRSTYLE_ADVICE (face_shape.py) — НЕ генерируется по значению метрики
↓
VISUALIZATION
  report/annotate.py                                               — cv2 линии/точки, те же *_points() функции
↓
PDF
  report/pdf_report.py  build_pdf_report()                          — ReportLab, DejaVu Sans, кликабельные ссылки
↓
TELEGRAM
  ОТСУТСТВУЕТ ПОЛНОСТЬЮ
```

---

## 21. Приоритеты на будущее (кратко, без реализации)

1. Подключить `gates.py`/`quality.py` к реальному пайплайну; добавить обработку `None` от extractor.
2. Развязать "документально исключённый, но фактически включённый" folklore-вес — принять осознанное решение и привести докстринг `scoring.py` в соответствие коду (или наоборот).
3. Добавить коррекцию/фильтрацию по roll перед symmetry/tilt-метриками, либо явно гейтить по porog roll в `gates.py` и реально его вызывать.
4. Убрать/использовать мёртвые поля (`FaceMetrics.gonial_angle_left/right`, `averageness`, дублирующийся вызов `facial_hair_likely`).
5. Либо добавить `score_leg_to_torso`/`score_hunter_eyes`, либо явно и видимо для пользователя пометить эти строки как "не влияет на балл".
6. Пересмотреть источник 13 полностью неаннотированных score-порогов (§7) — либо найти литературу, либо явно маркировать как "эвристика продукта".
7. `requirements.txt` привести в соответствие фактическим импортам.
8. Написать robustness-тесты на реальных фото с контролируемой пертурбацией (roll/yaw/crop/яркость) одного и того же лица.
9. Спроектировать и реализовать Telegram-слой с нуля — ничего не унаследовано.

---

## TOP-20 PROBLEMS TO FIX (в порядке приоритета)

1. (C2) `gates.py`/`quality.py` не подключены к пайплайну — score считается на фото любого качества/ракурса без предупреждения.
2. (C3) `extractor.extract() is None` не обрабатывается — падение без диагностики при отсутствии лица.
3. (C1) Roll нигде не учитывается — прямой риск ложной асимметрии/tilt на обычных селфи.
4. (C5) Документация `scoring.py` противоречит коду по поводу роли folklore-метрик в score.
5. (H4) `chin`/`subnasale` — единые точки отказа для 6+ метрик каждая; шум в одной точке коррелированно искажает половину отчёта.
6. (C4) `averageness` — заявленная strong-метрика полностью нерабочая (нет reference dataset).
7. (H3) `FaceMetrics.gonial_angle_left/right` считается вхолостую и никогда не используется (к тому же на неверном ракурсе).
8. (H5) `leg_to_torso_ratio`/`hunter_eyes_indicator` показываются как измеренные метрики, но не влияют на score.
9. (§7) 13 из 23 score-порогов не имеют указанного источника вообще.
10. (§7) 5 score-порогов явно откалиброваны под единственное тестовое фото, а не под литературу/популярную культуру, которую они якобы представляют.
11. (H1) Нет EXIF-ориентации — риск сорванной детекции на части телефонных фото.
12. (H2) `facial_hair_likely()` вызывается дважды с одинаковым входом — лишние вычисления и сигнал о нецелостной оркестрации.
13. (H6) Пороги цвета score-бейджа и текста вердикта продублированы в двух файлах.
14. (M5) Нет runtime-защиты от передачи front-landmarks в profile-only функции.
15. (§13/L1-L2) Часть визуализаций рисует одну линию на несколько метрик / не совпадает с реальной зоной измерения.
16. (M4) `requirements.txt` не отражает фактические зависимости — чистая установка не воспроизводима.
17. (§19) Нет ни одного теста на устойчивость к roll/crop/яркости на реальных фото.
18. (§10) `body_back.jpg` — мёртвый fixture, есть недоисследованная нестабильность `shoulder_to_hip_ratio` между front/back того же человека (1.79 vs 2.79 в предыдущем прогоне).
19. (§15) Telegram-слоя нет вообще — весь пользовательский flow нужно проектировать с нуля.
20. (M1/M2) Дублирование геометрических формул вручную вместо переиспользования `geometry.py` примитивов.

## TOP-20 THINGS THAT ARE ALREADY IMPLEMENTED WELL

1. Landmark-группы (глаза/губы/нос/брови/овал) берутся программно из `mediapipe.solutions.face_mesh.FACEMESH_*`, а не хардкожены вручную — снимает целый класс "неверный индекс" ошибок.
2. Единая точка правды для геометрии: `annotate.py` переиспользует ТЕ ЖЕ `*_points()`-функции, что и scoring — визуализация гарантированно не расходится с числом.
3. Explicit evidence-tier система (`strong/moderate/weak/folklore`) с разными весами вместо того, чтобы выдавать псевдонаучный единый балл.
4. Честные докстринги, фиксирующие находки на реальных фото (например, canthal tilt ~178°-баг, gonial angle front-vs-profile расхождение, symmetry yaw-чувствительность) — редкий случай, когда код документирует свои собственные ограничения, а не скрывает их.
5. `_band_score`/`_linear_score` с clipping — предотвращает уход score за [0,100] на экстремальных входах.
6. Graceful `None`-обработка отсутствующих измерений на уровне `_safe()`-обёрток в `metrics_body.py` (для body/posture) — секция не падает целиком из-за одной невидимой landmark-точки.
7. `VISIBILITY_THRESHOLD`-гейтинг в `metrics_body.py` перед использованием pose-точек — не выдаёт числа по невидимым/низкоуверенным landmarks.
8. Явное разделение front/back/side-применимости метрик тела зафиксировано в докстринге и подтверждено на реальных данных, а не только предположено.
9. Кликабельные PDF-ссылки от маркера на фото к строке таблицы — реализованы и явно проверены через `pypdf` на реальном сгенерированном файле, а не "предположительно работают".
10. Уникальность PDF-anchor по `dest_prefix` (индекс секции) — предотвращает коллизию одинаковых номеров маркеров в разных секциях.
11. Автоматическое сжатие/downscale изображений перед вставкой в PDF — контролируемый размер файла.
12. Явная калибровка `blur_threshold` на реальных фото вместо синтетики (докстринг `quality.py:60-72` честно объясняет, почему первая версия порога была бесполезна).
13. Beard-detection эвристика хоть и простая (edge-density), но применяется именно там, где она нужна (подавление gonial angle), а не притворяется полноценным классификатором.
14. Face-shape классификатор явно и многократно маркирован как "не наука, эвристика" — не выдаётся за истину.
15. Дизайн `MetricRow`/`ReportSection`/`SubScore` как чистых dataclass — разделение данных и рендеринга, PDF-слой не знает о CV-логике напрямую.
16. `EVIDENCE_WEIGHTS` и `_band_score`/`_linear_score` вынесены в один переиспользуемый модуль вместо разбросанных по коду магических формул.
17. Тесты используют синтетические фикстуры с точными ожидаемыми значениями (не just "не падает") — там, где они есть, они действительно проверяют математику, а не просто smoke-test.
18. Тесты реально ловили баги в этом проекте (canthal tilt sign bug, score box text wrap) — то есть тестовая дисциплина не декоративна, хотя и не покрывает robustness.
19. Разделение "что измеримо только anfas" / "что измеримо только profile" явно закреплено в имени функций и докстрингах, с эмпирическим подтверждением через реальные фото (не только теория).
20. PDF генерируется полностью in-memory-ориентированно на уровне изображений (JPEG в BytesIO, не временные файлы на диске) в `ClickableImage` — гигиенично с точки зрения будущего "не хранить фото" требования продукта.

---

*Аудит проведён без внесения изменений в код. Все находки — по факту чтения файлов, перечисленных в начале документа, плюс точечные `grep`-проверки, зафиксированные inline.*
