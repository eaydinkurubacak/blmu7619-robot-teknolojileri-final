# BLMU7619 – Robot Teknolojileri Final Projesi

İstanbul Üniversitesi-Cerrahpaşa, Bilgisayar Mühendisliği Tezli Yüksek Lisans (2026–2027 Güz)  
**Öğrenci:** Ensar Aydın Kurubacak (4801260349)

## Çalışma Ortamı
- **İşletim Sistemi:** Ubuntu 26.04 LTS
- **ROS 2:** Lyrical (`/opt/ros/lyrical`)
- **Simülasyon:** Gazebo Jetty (`gz-sim10`, `gz-gui10`, `ros_gz_sim`, `ros_gz_bridge`, `gz_ros2_control`)

## Depo Yapısı
```text
.
├── src/
│   ├── kitchenassist5_interfaces/   # Özel ThermalMeasurement.msg mesaj paketi
│   └── kitchenassist5_gazebo/       # KitchenAssist5 robotu, sanal MLX90614ACC sensör,
│                                    # karar FSM'i, değerlendirme, dinamik spawn ve monitor paneli
└── results/
    ├── result_exp1.json             # Deney 1–5 canlı Gazebo değerlendirme çıktıları
    ├── result_exp2.json
    ├── result_exp3.json
    ├── result_exp4.json
    └── result_exp5.json
```

---

## Soru 1: Sıcaklık Sensörlü Manipülatör ile Nesne Sınıflandırma ve Karar Sistemi

5 serbestlik dereceli **KitchenAssist5** manipülatörünün uç efektörüne (`thermal_sensor_link`, `y = +0,02 m`, `+Z` optik eksen) entegre edilen sanal **Melexis MLX90614ACC** kızılötesi termopil sensörü, zemin (`z = 0`) üzerindeki 6 nesneyi temassız olarak ölçer ve bağımsız karar düğümüyle `HOT` / `COLD` / `WARM` tepkileri (`RECOIL`, `COLD ZONE`, `WRIST WAVE`) üretir.

### Temel Bileşenler
- **Sanal Sensör (`thermal_sensor_node.py`):** 512 Fibonacci ışınlı 3B FOV ray-casting (`S(θ)`, `35°` FWHM, `30°` kesme, `d_max = 0,15 m`, `dominance ≥ 0,70`), örtülme (occlusion), yansıma düzeltmeli Stefan–Boltzmann radyometrisi ve FIR-512 gerilim gürültüsü (`σ_V = 2,70×10⁻⁷ V`, `10 Hz`).
- **Karar Mekanizması (`thermal_decision_node.py`):** Gerçek nesne sıcaklıklarına erişmeyen izole düğüm; `IDLE → APPROACH → MEASURE → CLASSIFY → REACT → NEXT_OR_DONE → DONE` durum makinesi, debounce + 10-örnek medyan + `std ≤ 1,0 °C` + `±2,0 °C` histerezis (`24 °C / 80 °C`) ve analitik IK (`h = 0,07 m`).
- **Değerlendirme (`thermal_evaluation.py`):** Ground-truth (`cold_max = 15 °C`, `hot_min = 100 °C`) karşılaştırması ve JSON raporlama.
- **Gerçek Zamanlı Monitor Paneli (`thermal_monitor_node.py`):** Gazebo Jetty GUI içine yerleşik `560×800 rgb8` canlı telemetri paneli.

### Derleme
```bash
source /opt/ros/lyrical/setup.bash
colcon build --packages-select kitchenassist5_interfaces kitchenassist5_gazebo
source install/setup.bash
```

### Çalıştırma (Soru 1)
```bash
# GUI + yerleşik Monitor Paneli ile deney çalıştırma (exp1, exp2, exp3, exp4, exp5):
ros2 launch kitchenassist5_gazebo thermal_inspection.launch.py experiment:=exp1

# Headless (GUI kapalı) çalıştırma:
ros2 launch kitchenassist5_gazebo thermal_inspection.launch.py experiment:=exp3 headless:=true

# Monitor Paneli kapalı GUI çalıştırma:
ros2 launch kitchenassist5_gazebo thermal_inspection.launch.py experiment:=exp5 enable_monitor:=false
```

### Topic ve Arayüz Doğrulama (Ayrı Terminalde)
```bash
source /opt/ros/lyrical/setup.bash && source install/setup.bash
ros2 interface show kitchenassist5_interfaces/msg/ThermalMeasurement
ros2 topic echo /thermal_sensor/temperature --once
ros2 topic echo /thermal_decision/state
ros2 topic echo /thermal_decision/alert
```

### Vize Regresyon Komutları
```bash
ros2 launch kitchenassist5_gazebo gazebo_spawn.launch.py
ros2 run kitchenassist5_gazebo fk_validation.py
ros2 run kitchenassist5_gazebo arm_move_sequence.py
ros2 run kitchenassist5_gazebo visualize_state.py
```

### Deney Sonuçları Özeti (`results/result_exp1..5.json`)
| Deney | Senaryo | Doğruluk | Sim. Süresi (s) | Ort. `dominance` (min) | Ort. `std` °C (maks) |
|---|---|---:|---:|---:|---:|
| `exp1` | Çok derinlikli/yükseklikli referans | 6/6 (%100,0) | 77,823 | 1,0000 (0,9999) | 0,1641 (0,2967) |
| `exp2` | 3 sıkı küme & sıcak/soğuk komşuluk | 6/6 (%100,0) | 78,470 | 0,9954 (0,9909) | 0,1494 (0,3641) |
| `exp3` | Dar ayak izi & FOV baskınlık sınırı | 6/6 (%100,0) | 78,039 | 0,8386 (0,7618) | 0,1752 (0,3504) |
| `exp4` | Düşük emisivite (`ε = 0,45–0,65`) | 6/6 (%100,0) | 77,992 | 0,9992 (0,9988) | 0,1620 (0,2505) |
| `exp5` | Birleşik asimetrik stres & zikzak | 6/6 (%100,0) | 79,306 | 0,9068 (0,8351) | 0,1639 (0,2404) |
| **Toplam / Ort.** | **5 Yerleşim × 6 Nesne = 30 Hedef** | **30/30 (%100,0)** | **78,326** | **0,9480 (0,7618)** | **0,1629 (0,3641)** |
