# SeaTrace Architecture

```mermaid
flowchart TD
    A[Public research data] --> B[Ingestion]
    C[IoT simulator] --> D[Validation]
    B --> D
    D --> E[Unified sensor stream]
    E --> F[Shipment feature engineering]
    F --> G[Leakage-safe train/test split]
    G --> H[Logistic Regression]
    G --> I[Random Forest]
    G --> J[HistGradientBoosting]
    H --> K[Model evaluation]
    I --> K
    J --> K
    J --> L[SHAP]
    K --> M[Risk engine]
    L --> M
    M --> N[Early warning]
    M --> O[Streamlit dashboard]
    M --> P[Sustainability scenarios]
```

## Deployment concept

For the optional IoT extension:

```text
Sensor simulator / physical sensor
          |
         MQTT
          |
   Local Mosquitto
          |
   Python consumer
          |
   validation + feature store
          |
       ML model
          |
      Streamlit
```

The initial version intentionally avoids cloud infrastructure so it can run on a normal laptop.
