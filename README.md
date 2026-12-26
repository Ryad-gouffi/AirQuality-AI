# AirQuality AIoT — Guide d'Installation, d'Exécution et de Reproductibilité

Ce document explique comment installer, configurer sans exposer de secrets, exécuter et vérifier le système complet **AirQuality** sous **Windows 10 / 11 + PowerShell + VS Code**.

---

## 1. Logiciels requis

- **Windows 10 / 11** avec **PowerShell 5.1+** et **VS Code**
- **Docker Desktop** (avec Docker Compose v2)
- **PlatformIO IDE** (extension VS Code) + **Wokwi Simulator** (extension VS Code)
- **ESP-IDF 6.1.0** (géré automatiquement par PlatformIO `espressif32 @ 8.0.0`, carte `esp32dev`)
- **Python 3.13** (environnements virtuels `.venv` pour Fog/Cloud et `ml/.venv` pour ML/évaluation)
- **GCC / MinGW-w64** (optionnel, uniquement pour exécuter localement la vérification C hors-ligne `edge_c_eval.c`)
- **Compte EMQX Cloud Serverless** (port TLS `8883`)

## 2. Dépendances Python et ESP-IDF

Les fichiers de dépendances exacts sont fournis dans `02_Code_Source/dependencies/` :
- `edge_dependencies.lock` (dépendances ESP-IDF : `espressif/esp_crt_bundle` / `mqtt` / `mbedtls`)
- `fog_requirements.txt` & `fog_requirements-lock.txt` (`paho-mqtt`, `requests`, `scikit-learn`, `joblib`, `pandas`, `numpy`)
- `cloud_requirements.txt` & `cloud_requirements-lock.txt` (`fastapi`, `uvicorn`, `pydantic`, `scikit-learn`, `joblib`, `pandas`, `numpy`)
- `ml_requirements.txt` (`scikit-learn`, `matplotlib`, `pandas`, `numpy`, `joblib`)

Exemple de création d'environnements propres sous PowerShell :
```powershell
# Depuis la racine du projet (ou FINAL/02_Code_Source)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r 02_Code_Source\dependencies\fog_requirements.txt
.\.venv\Scripts\python.exe -m pip install -r 02_Code_Source\dependencies\cloud_requirements.txt
```

## 3. Configuration sécurisée des identifiants (sans exposer de secrets)

Aucune clé, aucun certificat privé ni mot de passe n'est inclus dans cette archive. Avant la première exécution :

1. **Edge (`edge/main/secrets.h`) :**
   ```powershell
   Copy-Item edge\main\secrets.example.h edge\main\secrets.h
   ```
   Éditez `edge/main/secrets.h` localement et renseignez `MQTT_USERNAME` et `MQTT_PASSWORD`.

2. **Mosquitto Bridge (`infrastructure/mosquitto/mosquitto.conf`) :**
   ```powershell
   Copy-Item infrastructure\mosquitto\mosquitto.example.conf infrastructure\mosquitto\mosquitto.conf
   ```
   Éditez `infrastructure/mosquitto/mosquitto.conf` localement pour remplacer `<YOUR_EMQX_USERNAME>` et `<YOUR_EMQX_PASSWORD>`. Le certificat racine `emqx-ca.crt` est déjà présent.

## 4. Démarrage de l'infrastructure MQTT (Docker Mosquitto Bridge)

```powershell
# Lancer le conteneur Mosquitto Bridge en arrière-plan
docker compose -f infrastructure/docker-compose.yml up -d

# Vérifier l'état du conteneur
docker compose -f infrastructure/docker-compose.yml ps

# Consulter les journaux du bridge (rechercher CONNACK / SUBACK)
docker logs -f airquality-mqtt
```

Pour observer les messages MQTT reçus localement sur `127.0.0.1:1883` :
```powershell
docker exec -it airquality-mqtt mosquitto_sub -h localhost -t "airquality/#" -v
```

## 5. Compilation et lancement de la couche Edge (ESP32 + Wokwi)

```powershell
# Compiler le firmware ESP-IDF depuis le dossier edge/
pio run -d edge
```
Ouvrez ensuite le dossier `edge/` dans **VS Code** et lancez la simulation **Wokwi** (`wokwi.toml` pointe vers `.pio/build/esp32dev/firmware.bin`).
- L'ESP32 exécute automatiquement l'auto-test INT8 (`20/20`), se connecte à `Wokwi-GUEST`, génère un `boot_id`, puis publie sur `airquality/classroom_01/{measurements,class,alert}` via TLS `8883`.

## 6. Démarrage de la couche Cloud (FastAPI + Dashboard)

```powershell
cd cloud
python -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```
Vérification :
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
```
Ouvrez le tableau de bord dans votre navigateur :
- **http://127.0.0.1:8000/dashboard**

## 7. Démarrage de la couche Fog (Python + SQLite + Decision Tree)

Dans une nouvelle fenêtre PowerShell :
```powershell
cd fog
python main.py
```
Le service Fog initialise `airquality.db`, charge `models/decision_tree.pkl`, lance le thread de synchronisation `sync_worker` (toutes les 10 s), puis s'abonne à `airquality/classroom_01/#` sur `127.0.0.1:1883`.

## 8. Reproduire l'évaluation IA et les graphiques

Depuis la racine du projet :
```powershell
.\ml\.venv\Scripts\python.exe reports\ai_performance_evaluation\scripts\run_evaluation.py
.\ml\.venv\Scripts\python.exe reports\ai_performance_evaluation\scripts\generate_docs.py
```
Pour vérifier les modèles isolément :
```powershell
cd fog ; python model_inference.py
cd ..\cloud ; python model_inference.py
```

## 9. Vérification des bases de données et de la corrélation

```powershell
# État de la base Fog et synchronisation
cd fog ; python check_database.py ; python check_sync.py

# Comparaison unifiée Edge vs Fog vs Cloud via l'API Cloud
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/predictions/comparison?limit=5" | ConvertTo-Json -Depth 6
```

## 10. Arrêt propre des services

1. Arrêtez `fog/main.py` et `uvicorn` par `Ctrl+C`.
2. Arrêtez la simulation Wokwi dans VS Code.
3. Arrêtez Mosquitto Docker (sans `-v` pour conserver les volumes) :
   ```powershell
   docker compose -f infrastructure/docker-compose.yml down
   ```

## 11. Dépannage rapide

- **Aucune donnée n'arrive sur Fog :** vérifier `docker logs airquality-mqtt` (`CONNACK`/`SUBACK`), que Wokwi affiche `MQTT connected to broker`, et que `secrets.h` et `mosquitto.conf` utilisent les mêmes identifiants EMQX.
- **Échec TLS sur ESP32 :** vérifier `CONFIG_MBEDTLS_CERTIFICATE_BUNDLE=y` dans `edge/sdkconfig.defaults` et la présence de `emqx-ca.crt`.
- **Nuages de latence élevée sur Cloud (~30 ms) :** comportement attendu du modèle `random_forest.pkl` entraîné avec `n_jobs=-1` (répartition `joblib` par appel unitaire).
- **Échec `Cloud API Disconnected` sur Dashboard :** vérifier que `uvicorn` tourne bien depuis le dossier `cloud/` sur `127.0.0.1:8000`.
