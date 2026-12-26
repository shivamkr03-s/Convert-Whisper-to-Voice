# Architecture and data flows

Each Mermaid block can be rendered separately and exported as SVG. The trust boundary is one local operator. Downloads and exported datasets cross that boundary only on the operator's initiative.

## System and level 0 data flow

```mermaid
flowchart TD
 P[Participant] -->|Hindi clip and consent| S[SwarAI]
 S -->|Comparison and recording control| P
 R[Researcher] -->|Model settings| S
 S -->|Authorized dataset and metrics| R
```

## Level 1 data flow

```mermaid
flowchart TD
 C[React capture] --> A[Local API]
 A --> V[Decode and validate]
 V --> J[Inference queue]
 J --> M[Selected method]
 M --> O[WAV response]
 M -->|Opt in| H[(History)]
 V -->|Consented takes| D[Pair validation]
 D --> X[(SQLite and WAV files)]
 X --> Z[Dataset export]
```

## Level 2 direct inference and model architecture

```mermaid
flowchart TD
 A[Mono whisper] --> B[Trim and normalize]
 B --> C[Log Mel]
 B --> D[Frozen WavLM]
 B --> E[ECAPA]
 C --> F[Convolutional stem]
 D -->|Proposed| F
 F --> G[BiLSTM or Conformer]
 G --> H[Hidden states]
 E -->|Proposed affine conditioning| H
 H --> I[Pitch and voicing]
 H --> J[Mel decoder]
 I --> J
 J --> K[HiFi-GAN]
 K --> L[Generated WAV]
```

## Preprocessing and training

```mermaid
flowchart TD
 P[Paired export] --> V[Validate consent and speaker split]
 V --> W[Whisper features]
 V --> N[Normal Mel and pYIN]
 W --> A[Cepstral DTW]
 N --> A
 A --> D[Feature cache]
 D --> B[Pad batches and mask]
 B --> T[Fit mapper]
 T --> E[Validation loss]
 E -->|Improves| S[Best checkpoint]
 E -->|Patience remains| T
 S --> H[Held-out waveform evaluation]
```

## Request sequence

```mermaid
sequenceDiagram
 participant B as Browser
 participant A as FastAPI
 participant Q as Worker
 participant D as Storage
 B->>A: POST audio/convert
 A->>A: Validate method and capacity
 A->>Q: Queue clip
 A-->>B: Job ID
 loop Until complete
 B->>A: GET jobs/id
 A-->>B: Stage
 end
 opt History enabled
 Q->>D: Save WAV pair and metadata
 end
 Q-->>A: WAV or error
 B->>A: GET jobs/id
 A-->>B: Final result
 B->>A: DELETE jobs/id
```

## Database ER diagram

```mermaid
erDiagram
 SPEAKER ||--o{ PAIR : contributes
 SENTENCE ||--o{ PAIR : labels
 PAIR ||--|{ RECORDING : contains
 SPEAKER {
 string id PK
 int consent_at
 }
 SENTENCE {
 string id PK
 string transcript
 }
 PAIR {
 string speaker PK,FK
 string sentence PK,FK
 string condition
 int created
 }
 RECORDING {
 string speaker PK,FK
 string sentence PK,FK
 string kind PK
 string path UK
 string digest UK
 float duration
 }
 HISTORY {
 string id PK
 int created
 string method
 string transcript
 float seconds
 string input
 string output
 }
```

## Use cases

```mermaid
flowchart TD
 P[Speaker] --> C([Convert one clip])
 P --> V([Review both versions])
 P --> W([Withdraw local recordings])
 P --> D([Record a pair])
 R[Researcher] --> D
 R --> E([Export consented pairs])
 R --> T([Train and evaluate])
 R --> M([Compare results])
```

## Collection activity

```mermaid
flowchart TD
 A[Explain storage] --> B{Consent}
 B -->|No| C[End]
 B -->|Yes| D[Choose prompt]
 D --> E[Record normal and whispered takes]
 E --> F{Playback and quality checks}
 F -->|Fail| E
 F -->|Pass| G[Save pair]
 G --> H{Continue}
 H -->|Yes| D
 H -->|No| C
```
