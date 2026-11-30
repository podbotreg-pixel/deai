//! Тест-инфраструктура DI-NET.
//!
//! Сетевые тесты разных крейтов (`dinet-p2p`, `dinet-android`) поднимают
//! реальные мосты на loopback и видят друг друга через mdns. `cargo test`
//! запускает тест-бинари крейтов ПАРАЛЛЕЛЬНО, поэтому внутрипроцессного
//! `Mutex` недостаточно: нужен межпроцессный lock.
//!
//! `lock_net()` берёт эксклюзивный `flock` на общий файл в temp-каталоге.
//! Блокировка снимается при drop (в т.ч. при панике теста) и автоматически
//! освобождается ОС при завершении процесса — stale-lock невозможен.

use std::fs::File;

/// Держатель сетевого lock'а: живой, пока жива переменная в тесте.
pub struct NetGuard {
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    _guard: std::sync::MutexGuard<'static, ()>,
}

/// Взять межкрейтовый lock сетевых тестов (блокирует до освобождения).
#[cfg(unix)]
pub fn lock_net() -> NetGuard {
    use std::os::unix::io::AsRawFd;

    let path = std::env::temp_dir().join("dinet-net-tests.lock");
    let file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&path)
        .unwrap_or_else(|e| panic!("сетевой lock {}: {e}", path.display()));
    // SAFETY: flock — обычный syscall над живым fd; файл держим в NetGuard.
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
    assert_eq!(rc, 0, "flock {}: {}", path.display(), std::io::Error::last_os_error());
    NetGuard { file }
}

#[cfg(unix)]
impl Drop for NetGuard {
    fn drop(&mut self) {
        use std::os::unix::io::AsRawFd;
        // SAFETY: fd жив, пока жив self.file; ошибка разблокировки не критична
        // (ОС освободит lock при закрытии файла).
        unsafe {
            libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

/// Не-Unix фолбэк: внутрипроцессный mutex (CI и целевые платформы — Unix).
#[cfg(not(unix))]
pub fn lock_net() -> NetGuard {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    NetGuard {
        _guard: LOCK.lock().unwrap_or_else(|e| e.into_inner()),
    }
}
