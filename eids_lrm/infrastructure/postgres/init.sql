-- ─────────────────────────────────────────────────────────────────────────────
-- EIDS + LRM Suite  |  Database Schema
-- Run automatically by Docker on first start
-- ─────────────────────────────────────────────────────────────────────────────

-- Enable PostGIS spatial extension
CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ─── EIDS: Emotion Sessions ───────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS emotion_sessions (
    id               UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_start    TIMESTAMPTZ NOT NULL,
    session_end      TIMESTAMPTZ,
    vehicle_id       VARCHAR(64) NOT NULL,
    total_frames     INTEGER DEFAULT 0,
    created_at       TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS emotion_events (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id          UUID REFERENCES emotion_sessions(id) ON DELETE CASCADE,
    timestamp           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    emotion_class       VARCHAR(20) NOT NULL,
    confidence          FLOAT NOT NULL CHECK (confidence BETWEEN 0.0 AND 1.0),
    arousal             FLOAT,
    valence             FLOAT,
    face_visible        BOOLEAN DEFAULT TRUE,
    voice_active        BOOLEAN DEFAULT FALSE,
    vehicle_speed_kmh   FLOAT,
    response_tier       SMALLINT CHECK (response_tier BETWEEN 0 AND 5),
    response_actions    JSONB,
    source_weights      JSONB
);

CREATE INDEX IF NOT EXISTS idx_emotion_session
    ON emotion_events(session_id, timestamp);

-- ─── LRM: Road Anomalies ──────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS road_anomalies (
    id                UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    location          GEOGRAPHY(POINT, 4326) NOT NULL,
    anomaly_type      VARCHAR(30) NOT NULL,
    severity          SMALLINT DEFAULT 2 CHECK (severity BETWEEN 1 AND 5),
    observation_count INTEGER DEFAULT 1,
    confidence        FLOAT NOT NULL DEFAULT 0.5,
    first_seen        TIMESTAMPTZ DEFAULT NOW(),
    last_confirmed    TIMESTAMPTZ DEFAULT NOW(),
    expires_at        TIMESTAMPTZ,
    road_speed_kmh    FLOAT,
    z_axis_peak_g     FLOAT,
    is_confirmed      BOOLEAN DEFAULT FALSE,
    is_active         BOOLEAN DEFAULT TRUE,
    road_name         VARCHAR(255),
    raw_metadata      JSONB
);

CREATE INDEX IF NOT EXISTS idx_anomaly_location
    ON road_anomalies USING GIST(location);
CREATE INDEX IF NOT EXISTS idx_anomaly_active
    ON road_anomalies(is_active, anomaly_type);

CREATE TABLE IF NOT EXISTS crowd_observations (
    id           UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    anomaly_id   UUID REFERENCES road_anomalies(id) ON DELETE CASCADE,
    observed_at  TIMESTAMPTZ DEFAULT NOW(),
    vehicle_hash VARCHAR(64) NOT NULL,
    confidence   FLOAT NOT NULL,
    speed_kmh    FLOAT
);

-- ─── Seed: example Kampala road anomalies (for demo) ─────────────────────────

INSERT INTO road_anomalies (location, anomaly_type, severity, observation_count, confidence, is_confirmed, road_name, z_axis_peak_g)
VALUES
    (ST_MakePoint(32.5811, -0.3136)::geography, 'pothole',   4, 5, 0.91, TRUE,  'Kampala Road',          3.4),
    (ST_MakePoint(32.5750, -0.3100)::geography, 'speedbump', 2, 3, 0.85, TRUE,  'Jinja Road',            1.8),
    (ST_MakePoint(32.5900, -0.3200)::geography, 'debris',    3, 2, 0.60, FALSE, 'Entebbe Expressway',    2.1),
    (ST_MakePoint(32.5680, -0.3250)::geography, 'pothole',   5, 8, 0.97, TRUE,  'Masaka Road',           4.1)
ON CONFLICT DO NOTHING;
