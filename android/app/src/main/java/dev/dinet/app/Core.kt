package dev.dinet.app

/**
 * Мост в Rust-ядро (крейт dinet-android, libdinet_phone.so).
 * JNI-ABI рукописный: таблица функций берётся по спец-индексам,
 * страж ABI проверяется при open() — при несходстве Java получает
 * false/пустую строку + RuntimeException.
 */
object Core {
    init {
        System.loadLibrary("dinet_phone")
    }

    /** Открыть/создать ядро в каталоге данных приложения (UI; GGUF
     *  автозагружается, если путь сохранён). */
    external fun open(dir: String): Boolean

    /** Фоновый open: уже открытое ядро не трогает, иначе открывает без
     *  автозагрузки GGUF — воркерам модель не нужна. */
    external fun openLite(dir: String): Boolean

    /** Ход чата: ответ реплики роя (микроязык) или шаблон RAG. */
    external fun turn(prompt: String): String

    /** Учительская пара: 4 слова контекста + 1 слово-ответ из LEX. */
    external fun teach(prompt: String, answer: String): String

    /** Импорт локального документа в RAG-память (текст, до ~1 МБ).
     *  Документ режется на фрагменты и остаётся на устройстве. */
    external fun rememberDoc(text: String): String

    /** Загрузить локальный GGUF по абсолютному пути (файл уже скопирован
     *  в filesDir/models). Путь сохраняется и переживает force-stop.
     *  Долгий вызов: только с фонового потока. */
    external fun loadModel(path: String): String

    /** Выгрузить GGUF и забыть путь: чат снова на toy-реплике роя. */
    external fun unloadModel(): String

    /** Статус GGUF: имя, МиБ, загрузка, ходы и длительность хода. */
    external fun modelStatus(): String

    /** Счётчики одной строкой: модель/ходы/пары/память/эры/чек-пойнты. */
    external fun stats(): String

    /** «Что осталось на устройстве»: счётчики, байты локальных файлов,
     *  состояние согласия на сетевой вклад. */
    external fun deviceStats(): String

    /** Фоновый вклад (WorkManager): эра роя по новому материалу; ядро
     *  поднимает себя сам (воркер стартует без UI). */
    external fun tick(): String

    /** Запомнить адрес роя (deep-link dinet://cmd/peer?addr=ip:порт). */
    external fun peer(addr: String): Boolean

    /** Адреса роя, по одному на строку (экран «Сеть»). */
    external fun peers(): String

    /** Согласие на сетевой вклад; по умолчанию false (сеть роя выключена). */
    external fun netConsent(): Boolean

    /** Включить/выключить сетевой вклад; false — не сохранилось.
     *  Флаг durable: его видит и фоновый воркер в свежем процессе. */
    external fun setNetConsent(on: Boolean): Boolean

    /** Сетевой вклад (WorkManager): dial роя, серия эр на реальном TCP
     *  до чек-пойнта REVEAL; ядро поднимает себя сам. Без согласия —
     *  честная ошибка, мост не поднимается. */
    external fun net(): String

    /** Лёгкий probe роя (экран «Рой», «Обновить состав»): dial адресов,
     *  волна состава до тишины — без эр; состав персистит. */
    external fun probe(): String

    /** Статистика роя (экран «Рой»): адреса, последний состав,
     *  «видели N мин назад», вклад (эры/чек-пойнты/прокси/записи сети). */
    external fun swarmStats(): String
}
