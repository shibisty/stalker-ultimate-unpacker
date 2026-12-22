# Плагины игр

Сама программа знает X-Ray: архивы, уровни, модели и SDK. Всё остальное подключается плагинами: Metro, Survarium, Анабиоз, CS:GO, CS2 и будущие игры. Плагин умеет три вещи:

1. **Читать** файлы игры: её архивы становятся частью дерева файлов.
2. **Показывать** уровни, модели и текстуры во вьюпорте.
3. **Переносить** уровень в S.T.A.L.K.E.R. Кнопка «Редактор» превращает уровень в сцену SDK в папке S.T.A.L.K.E.R. и открывает её в редакторе. Там сцену можно править, а «В игру» собирает её нашим xrLC, строит AI-сетку и граф, расставляет предметы и лампы и выдаёт билет.

Плагин обязан делать только первое. Остальное добавляется по мере готовности.

## Где лежат плагины

| Откуда | Что |
|---|---|
| `suu/plugins/<id>/` | плагины, которые идут с программой (`metro`, `survarium`, `cryostasis`, `source`) |
| `plugins/<id>/` рядом с `main.py` | ваши плагины: папка, в ней `__init__.py` |
| переменная окружения `SUU_PLUGINS` | ещё папки с плагинами; разделитель как в `PATH` (`;` в Windows) |

Плагин — это пакет Python, у которого на уровне модуля есть `PLUGIN`: экземпляр подкласса `suu.core.plugin_api.GamePlugin`. Если плагин падает при загрузке, программа продолжает работать без него, а ошибка попадает в `plugin_api.errors`. Плагин с тем же `id`, загруженный позже, заменяет прежний. Так встроенный плагин можно подменить своим.

## Самый маленький плагин

```python
# plugins/mygame/__init__.py
from suu.core.plugin_api import GamePlugin


class MyGame(GamePlugin):
    id = "mygame"
    title = "My Game"                       # карточка на стартовой странице
    card = "game.mygame"                    # ключ текста карточки
    games = {"mygame": "My Game (MyEngine)"}
    locales = {"ru": {"game.mygame": "MyEngine: архивы .pak"},
               "en": {"game.mygame": "MyEngine: .pak archives"}}

    def mount(self, root):                  # открыта папка игры
        from .pak import PakArchive         # ваш класс, см. ниже
        import os
        p = os.path.join(root, "data.pak")
        if not os.path.isfile(p):
            return []
        arc = PakArchive(p)
        arc.prefix = "data/"                # где файлы появятся в дереве
        return [arc]

    def detect(self, vfs):                  # это наша игра?
        return "mygame" if any(a.kind == "mypak" for a in vfs.archives) else None


PLUGIN = MyGame()
```

Если игра хранит файлы россыпью, как Анабиоз (`Data/`), `mount` не нужен: программа сама покажет папку в дереве, а у узлов будет `node.disk` — путь на диске. Достаточно `detect` по `vfs.source` (папка игры) и `level_of` по имени файла. Так устроен `suu/plugins/cryostasis`.

Архив — подкласс `suu.core.archive.Archive`. В нём заполняется `entries` (`Entry(path, offset, real, packed, method)`) и пишется `read(entry) -> bytes`. Поле `kind` нужно, чтобы `detect` узнал свой архив. Пути в `entries` пишутся через `/`, в нижнем регистре или как в игре. Дерево, распаковка, поиск и упаковка дальше работают сами.

## Все методы

Все методы необязательные. По умолчанию каждый «ничего не делает».

### Файлы

| Метод | Когда вызывается | Что вернуть |
|---|---|---|
| `mount(root)` | открыта папка | `[Archive]` с заданным `.prefix` |
| `skip_files(root)` | там же, до сканирования архивов X-Ray | пути файлов игры, которые нельзя открывать как `.db` X-Ray (у Survarium это `resources.NN.db`) |
| `is_archive_name(name)` | дерево решает, можно ли раскрыть файл как архив | `True` для своих индексов (`content.vfi`) |
| `open_archive(path)` | открыт отдельный файл («Архив или файл») | `Archive` или `None` |
| `detect(vfs)` | после монтирования | id из `games` или `None` |

### Просмотр

| Метод | Что вернуть |
|---|---|
| `level_of(node, vfs)` | для узла дерева, который является уровнем игры, — «хэндл» (любое значение, например словарь с путями); иначе `None` |
| `load_level(handle, node, vfs, stage)` | `(r, resolver)`. `r["meshes"]` — список мешей (формат ниже); можно добавить `r["start"] = ((x,y,z), (fx,fy,fz))` — где встаёт камера. `resolver(имя текстуры)` возвращает байты DDS; у функции должны быть атрибуты `.node(имя)` (узел дерева или `None`) и `.prefetch(имена)` |
| `level_rows(r)` | строки панели свойств: `[("format", "..."), ("метка", "значение")]` |
| `load_model(node, data, vfs)` | для файла модели — словарь `{"format", "type", "meshes", "bones", "motion_refs", "verts", "tris"}`, иначе `None` |
| `model_exts` (атрибут) | расширения файлов (`(".uasset",)`), которые просмотрщик открывает как модель через `load_model` |
| `model_resolver(node, vfs)` | resolver текстур модели, или `None`, тогда используется встроенный |
| `load_image(node, vfs)` | байты DDS (или любого изображения) для файла, который программа сама не прочтёт, иначе `None` |

Меш — это словарь массивов numpy в системе координат X-Ray (левая, Y вверх, метры):

| Ключ | Тип | Что |
|---|---|---|
| `pos`, `nor` | `(n, 3) float32` | вершины и нормали |
| `uv` | `(n, 2) float32` | текстурные координаты |
| `uv2` | `(n, 2) float32` | координаты лайтмапа (нули, если его нет) |
| `light` | `(n, 4) uint8` | rgb + доля неба (например `[0, 0, 0, 160]` без запечённого света) |
| `sun` | `(n,) uint8` | солнце |
| `lmap` | `str` | имя текстуры лайтмапа или `""` |
| `idx` | `(m, 3)` | треугольники |
| `texture`, `shader`, `material` | `str` | для alpha-test `shader` содержит `aref` |
| `inst` | `(m,) int32` | `-1` |

Если игра хранит координаты иначе, переводите их в плагине.

### Перенос в S.T.A.L.K.E.R.

| Метод | Что делает |
|---|---|
| `level_name(handle)` | имя уровня в S.T.A.L.K.E.R. по умолчанию (латиница, цифры, `_`) |
| `to_sdk(handle, node, vfs, name, game_folder, target, progress, source)` | делает сцену SDK: вызывает `suu.core.transfer.to_sdk(name, game_folder, converter, target, progress, indoor, source)` со своим конвертером |

Атрибуты: `level_prefix` (например `"metro_"`), `editor_keys` (ключи локализации окна: `<keys>.title`, `<keys>.info`).

**Конвертер** имеет сигнатуру `converter(out_raw, out_gamedata, game_read, progress, target) -> report` и пишет:

- `rawdata/levels/<name>.level`. Это `sdk.level_ltx(name, sdk.guid())` с `[build_params] xrlc = soc|cs`; там же можно задать `sun_dir = x,y,z`.
- `rawdata/levels/<name>/scene_object.part`, `sector.part`, `light.part` (LTX через `sdk.part_ltx`). Примеры — `plugins/metro/scene.py`, `plugins/survarium/scene.py`.
- `rawdata/objects/levels/<name>/…object` через `sdk.write_object(meshes, surfaces, flags)`. Если флаг `sdk.EO_MULTIPLE_USAGE` выставлен, это проп (MU, шейдер `def_shaders\def_objects_lod`). Если флага нет, это статика с лайтмапом.
- текстуры в `<out_gamedata>/textures/<папка игры>/…dds`;
- `rawdata/levels/<name>/` + `suu.core.transfer.POINTS_FILE` — JSON с тем, что нужно игре:

  | Ключ | Что |
  |---|---|
  | `start` | `[x, y, z]` старта |
  | `seeds` | точки на земле, от которых растёт AI-сетка |
  | `lamps` | `[{pos, color, brightness, range, anim}]` — станут висячими лампами R2; с `dir` (единичный вектор) и `cone` (полный угол, радианы) — прожектором |
  | `fires` | `[[x, y, z]]` — костры |
  | `pickups`, `pickup_visuals` | предметы и монстры: `[класс, id, [x, y, z], модель, ""]`, см. `core/transfer/items.py`. Класс можно задать прямо: `"monster:dog\|pseudodog"` (первый вид, что есть в all.spawn игры) или `"item:medkit"` |
  | `people`, `people_visuals` | люди: `[id, [x, y, z], yaw, модель, "", сообщество]` и `{модель: визуал OGF}`, см. `core/transfer/npc.py`. Сообщество `"zombied"` делает их враждебными зомбированными |

- по желанию `rawdata/levels/<name>/level.details` — готовая трава (`plugins/survarium/scene.py: grass_details`);
- по желанию `rawdata/levels/<name>/ps.part` — системы частиц игры (`decompile_parts.particle_object`); «В игру» делает из него `level.ps_static`. Имена брать из `particles.xr` целевой игры (пример — снег и дымка в `plugins/cryostasis/scene.py`).

`report` должен содержать хотя бы `static_objects`, `mu_placed`, `lamps`, `textures`: эти числа видит пользователь.

`game_read(path)` читает файл целевой игры (`shaders_xrlc.xr`, `gamemtl.xr`, `all.spawn`…), уже с учётом её распакованных файлов.

Полезное из ядра:

- `transfer.material_of(имя, имена материалов)` подбирает материал gamemtl по словам в имени;
- `transfer.placeholder_dds(серый)` даёт текстуру-заглушку: игра падает на пустом или отсутствующем имени текстуры, заглушка это предотвращает;
- `decompile._pick_xrlc(lib, collision, vertex, rendering, engine)` выбирает шейдер xrLC для поверхности;
- `transfer.textures.TextureSink(out_gamedata, папка, dds, image, name)`: текстуры сцены в `gamedata/textures/<папка>/…`; `use(t, {"normal": …})` для текстуры с картой нормалей делает бамп X-Ray (`_bump`, `_bump#`) и строку в `textures.ltx`; `write(game_read)` пишет всё. Примеры: `plugins/cryostasis`, `plugins/source`;
- `transfer.human_ogf`: человек с Biped-скелетом (`bip01_*`) → OGF сталкера на скелете игры, с её анимациями и физикой. `find_template(game_read)` берёт сталкера игры, `build(model, tpl, tex_of)` собирает модель: `model` — кости, части со скиннингом (`bones`, `weights`), бинд каждой кости (`world`) и поворот (`turn`). Примеры: `plugins/metro/people.py`, `plugins/cryostasis/people.py`.

Дальше программа всё делает сама: открывает сцену в редакторе, «Игра» возвращает к просмотру исходной игры, а «В игру» вызывает `transfer.sdk_to_game`.

## Чего не делать

- Не писать в папку исходной игры: она открыта только для чтения.
- Не тянуть тяжёлые модули на уровне пакета. Импортируйте их внутри методов, тогда программа стартует быстро.
- Не держать открытые файлы без блокировки, если `read` вызывается из нескольких потоков: вьюпорт грузит текстуры параллельно (см. `plugins/survarium/vostok.py`).
- Не оставлять пустых имён текстур в сцене.

## Пошагово для новой игры

1. Найти формат архивов (в gmvjs для многих игр он уже разобран: `packages/<движок>`). Написать `Archive` и `mount`. Открыть папку игры в программе, проверить дерево и распаковку.
2. Найти уровень: какой файл его описывает и как геометрия и объекты ложатся в мир. Написать `level_of` и `load_level`, проверить во вьюпорте.
3. Модели и текстуры: `load_model`, `load_image`, если нужно.
4. Конвертер в SDK и `to_sdk`. Начать со статики и пропсов. Свет: если в игре он запечён, его можно перенести, как у Metro (`metro_light_points` + `xrlc.CARRY_FILE`); если нет, наш xrLC посчитает солнце, небо и лампы сам, как у Survarium.
5. Тесты в `tests/test_<id>.py` на синтетических данных. Реальные файлы игры в репозиторий не кладутся.

Встроенные плагины — живые примеры:

- `suu/plugins/metro/` — свои архивы, запечённый свет, предметы, люди, костры;
- `suu/plugins/survarium/` — свой архив, свет считает наш xrLC, трава в `level.details`;
- `suu/plugins/unreal5/` — Unreal Engine 5, S.T.A.L.K.E.R. 2. Папка игры (или `Stalker2/Content/Paks`) монтирует каждый `.utoc` с его `.ucas` как архив дерева (`iostore.py`: таблица, блоки, индекс каталогов, хеши BLAKE3 в `blake3.py`); блоки Oodle Kraken — `native_rs/src/kraken.rs` (`suu_native.oodle`), без него — `kraken_py.py` (медленно). Пакеты Zen (`zen.py`), нативные классы из `global.utoc`, схема классов игры `stalker2.schema` (форма gmvjs "GMVS", снята с `Stalker2-Win64-Shipping.exe`, sha256 в `schema.py`), неверсионные свойства (`props.py`). `.uasset` открывается как модель (StaticMesh — первый LOD с геометрией, SkeletalMesh — со скелетом, `mesh.py`; текстуры цвета — из параметров материалов с подъёмом по родителям, `game.py`) или как изображение (Texture2D → DDS, виртуальные текстуры собираются из тайлов, `texture.py`). Оси UE (см, Z вверх) → X-Ray: (y, z, x)·0.01; Прозрачность — по режиму смешивания материала (`BlendMode`: Opaque / Masked / Translucent, из `BasePropertyOverrides` инстанса или вверх по родителям), а не по альфе текстуры: у непрозрачных материалов UE в альфе лежит шероховатость или высота; плагин ставит мешу `kind`, и просмотрщик (`ui/scene.py kind_of`) не угадывает вид по именам. Уровни: `.umap` ячейки World Partition (`map.py`) — компоненты статичных мешей по цепочкам AttachParent с архетипами Blueprint, экземпляры (ISM/HISM), сплайн-меши (`spline.py`), запечённая растительность (`foliage.py`), ландшафт из карт высот (`landscape.py`) с картой цвета террейна (виртуальная текстура, куски 1024 px: `ue5terrain@мип_x_y`); маленькая ячейка открывается вместе с другими сетками над тем же местом и ландшафтом под ним. `WorldMap_WP.umap` — весь мир потоком (`world.py`, `ui/glstream.py`): ландшафт целиком каскадами детализации (шаг 1…32 квада по расстоянию, юбки против щелей), ячейки содержимого вокруг камеры (LOD мешей по расстоянию), HLOD для дальнего плана. Размещения (`r["placements"]`) — основа будущего переноса в X-Ray. Перенос в X-Ray (`transfer.py`, кнопка Editor): квадрат 128–1024 м вокруг открытой ячейки или камеры (весь мир) → сцена SDK: Architecture, сплайн-меши и крупные меши — статикой по квадратам 128 м, мелкие пропсы, деревья и кусты (LOD 2) — MU-объектами (листва `flora\leaf_wave`), маски и полупрозрачное пропсов — статикой, ландшафт — сетка 2 м: карта цвета игры × детальные текстуры 4 главных слоёв грунта (`T_<слой>_…_DP`) по маске из весов слоёв — свой BmmD-шейдер террейна (копия террейнового шейдера игры-цели в `gamedata/shaders.xr`, ассоциация детали в `textures.ltx`), освещение — неявное (implicit) как у xrLC: наш xrLC (`[build_params] implicit`) печёт `<текстура>_lm` и альфу-hemi в папку уровня; трава (`GrassBakedFoliage`) — детальные объекты `level.details` (`core/details.write`, общий с Survarium), лампы ячеек (point/spot/rect), текстуры `gamedata/textures/s2/…` (DXT5 с мипами, бампы из карт нормалей), AI-сетка — от точек ландшафта каждые 32 м. Ось UE → X-Ray — циклическая перестановка, порядок вершин треугольников переворачивается. Плагин может просить в диалоге Editor свои настройки: `GamePlugin.editor_options` (их значения и камера приходят в `to_sdk(..., options=)`).
- `suu/plugins/source/` — CS:GO и CS2. CS:GO (Source 1): архив VPK, карта BSP, модели MDL, текстуры VTF, свет из запечённых ламп карты, бампы, смешивание двух текстур рельефа ступенями (`game.wvt_split`). CS2 (Source 2, `game2.py`): папка `game/csgo` с `pak01_dir.vpk` и `game/core`; карта — файл `maps/<карта>.vpk` (в нём `world.vwrld_c`, узлы мира `.vwnod_c` с объектами и агрегатами, сущности `.vents_c`); модели vmdl_c со сжатием meshopt (`meshopt.py`, `s2mesh.py`), данные KV3 (`kv3.py`, LZ4/Zstandard в `s2codec.py`), текстуры vtex_c → DDS (`vtex.py`; BC7 и ATI — через `core.dds` и DXT5), нормали CS2 — полуоктаэдрические (RG), материалы vmat_c: цвет, нормаль, второй слой (`F_LAYERS`, `csgo_environment_blend`: смешивание по краске вершин `VertexPaintBlendParams`, канал R — доля второго слоя, G — третьего, B — мокрость), альфа-тест, прозрачность, декали, стекло (`g_tGlassTintColor` полупрозрачной текстурой). Оттенки агрегатов и объектов мира (`m_vTintColor`, с маской `g_tTintMask` и `F_NOTINT`) становятся вариантами текстур `_tintRRGGBB` (шаг 1/8), скины пропсов — группы материалов `m_materialGroups`. Карты мастерской берут недостающее из `game/csgo_community_addons/<карта>/<карта>_dir.vpk`, материалы, которых нет нигде, скрываются. Сделанные текстуры (ступени смешивания, оттенки) ограничены 1024 точками (`DERIVED_MAX`). Свет — сущности `light_omni2/spot/barn/rect`, солнце — `light_environment`. Обе игры отдают одно и то же (`level()` с `sectors`, `props`, `lamps`, `players`, `sun`), поэтому `scene.py` общий;
- `suu/plugins/cryostasis/` — файлы россыпью, без архивов; формат разобран по gmvjs (`packages/atmosfear`); TGA/BMP превращаются в DDS (`images.py`), лампы берутся из эмиттеров уровня.
