//! swarmkeeper — ЖИВОЙ СМОТРИТЕЛЬ роя (M3): N вечных узлов на реальном
//! TCP+Noise+Yamux+gossipsub; перед КАЖДОЙ эрой перечитывают состав
//! (Hello-волна), поэтому внешние клиенты (телефон) входят в любой
//! момент и участвуют наравне. Реестры клиентов — в каталоге рана.
//!
//! ```sh
//! cargo run -p dinet-p2p --bin swarmkeeper -- 3 9300 /tmp/opencode/skeeper
//! # телефон dial'ит 10.0.2.2:9300..9302 (эмулятор) или <LAN-IP>:9300..9302
//! ```

use std::time::Duration;

fn main() -> Result<(), String> {
    let n: u16 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(3);
    let port0: u16 = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(9300);
    let dir = std::env::args()
        .nth(3)
        .unwrap_or_else(|| "/tmp/opencode/skeeper".to_string());
    std::fs::create_dir_all(&dir).map_err(|e| format!("каталог {dir}: {e}"))?;
    let era_path = std::path::Path::new(&dir).join("era.txt");
    // счётчик эр минёра переживает рестарт смотрителя
    let era0 = std::fs::read(&era_path)
        .ok()
        .and_then(|b| b.as_chunks::<4>().0.iter().next().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .unwrap_or(0);

    println!("поднимаю {n} смотрителей на портах {port0}..{} (эра старт {era0})...", port0 + n - 1);
    let mut bridges = Vec::new();
    let mut node_ids = Vec::new();
    let mut node_seeds = Vec::new();
    let mut used_ids = std::collections::HashSet::new();
    for i in 0..n {
        let listen = format!("/ip4/0.0.0.0/tcp/{}", port0 + i);
        // ЛИЧНЫЙ ключ смотрителя: генерируется при первом запуске и
        // персистится (0600). Не `[i;32]` — такой ключ знают все, и любой
        // мог бы подписывать кадры от имени смотрителя.
        let seed_path = std::path::Path::new(&dir).join(format!("keeper-{i}.seed"));
        let seed = dinet_crypto::load_or_create_seed(&seed_path)
            .map_err(|e| format!("seed смотрителя {i}: {e}"))?;
        let pubkey = dinet_crypto::Ed25519Signer::from_seed(&seed).pubkey();
        // GossipBridge выводит id узла из первых двух байт pubkey; сдвигать
        // его нельзя — иначе id и подпись разойдутся. Коллизия 1/65536:
        // честно падаем с подсказкой, пока NodeId не станет полным хешем.
        let node_id = u16::from_be_bytes([pubkey[0], pubkey[1]]);
        if !used_ids.insert(node_id) {
            return Err(format!(
                "коллизия NodeId {node_id} у смотрителя {i}; удалите {} или задайте другой каталог",
                seed_path.display()
            ));
        }
        println!("смотритель {i}: узел {node_id} (pub {:02x}{:02x}…)", pubkey[0], pubkey[1]);
        bridges.push(
            dinet_p2p::GossipBridge::spawn_on(node_id, seed, &listen)
                .map_err(|e| format!("узел {node_id}: {e}"))?,
        );
        node_ids.push(node_id);
        node_seeds.push(seed);
    }
    for (i, b) in bridges.iter().enumerate() {
        for j in 0..n as usize {
            if i != j {
                // промах dial — не беда: mdns сам досвяжет соседей на хосте
                let _ = b.dial_str(&format!("127.0.0.1:{}", port0 + j as u16));
            }
        }
    }
    std::thread::sleep(Duration::from_millis(1600)); // graft mesh

    let (tx, rx) = std::sync::mpsc::channel::<Result<(), String>>();
    for i in 0..n as usize {
        let bridge = bridges.remove(0);
        let node_id = node_ids[i];
        let seed = node_seeds[i];
        let reg = std::path::Path::new(&dir).join(format!("r{i}.dlog"));
        let era_p = era_path.clone();
        let tx = tx.clone();
        std::thread::Builder::new()
            .name(format!("keeper-{i}"))
            .spawn(move || {
                let out = dinet_p2p::swarm_net::keeper_worker(
                    node_id,
                    i == 0, // минёр — первый смотритель (счётчик эр)
                    seed,
                    bridge,
                    &reg,
                    dinet_node::swarm::SimConfig::default(),
                    2026,
                    era0,
                    Some(era_p),
                    0,
                    true,
                );
                let _ = tx.send(out.map(|_| ()));
            })
            .map_err(|e| format!("поток узла {node_id}: {e}"))?;
    }
    println!(
        "смотрители живы; адреса для клиентов: 127.0.0.1:{port0}..{} (телефон-эмулятор: 10.0.2.2:{port0}..{})",
        port0 + n - 1,
        port0 + n - 1
    );
    // главный поток держит процесс (результаты смотрителей — только для
    // диагностики: живой смотритель не завершается, кроме падения моста)
    loop {
        match rx.recv_timeout(Duration::from_secs(3600)) {
            Ok(Ok(())) => println!("[смотритель] сессия завершена (лимит эр?)"),
            Ok(Err(e)) => println!("[смотритель] упал: {e}"),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    Ok(())
}
