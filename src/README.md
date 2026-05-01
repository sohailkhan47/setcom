# Secure Satellite Communication Architecture Simulator

This project presents a simulation framework for analyzing secure communication mechanisms in Low Earth Orbit (LEO) satellite networks. The focus is on comparing Post-Quantum Cryptography (PQC), Quantum Key Distribution (QKD) using the BB84 protocol, and a hybrid approach that combines both techniques.

The goal is to study how these approaches differ in terms of latency, throughput, security strength, and key generation performance under different network conditions.


# Research Scope

The simulator is designed as a system-level framework for comparative analysis. It does not attempt to model full physical-layer satellite communication, but incorporates **physics-based Doppler effects** to improve realism while maintaining manageable complexity.

The study is based on four main components:

* LEO satellite network modeling
* QKD-based key generation
* PQC-based cryptographic operations
* Hybrid PQC + QKD integration


# Network Model

The network is represented as a simplified LEO satellite constellation using a graph-based topology. It includes:

* Satellite-to-satellite and ground-to-satellite links
* Multi-hop routing between ground stations
* Distance-based latency estimation
* Link jitter and packet loss
* Physics-based Doppler modeling using satellite motion

The topology remains static within each simulation run.


# Doppler Modeling (Updated)

The simulator includes **physics-based Doppler modeling** derived from relative motion between satellites and ground stations.

Doppler shift is computed using:

f_d = (v_r / c) * f_c

Where:
* f_d = Doppler shift (Hz)
* v_r = radial velocity between transmitter and receiver
* c = speed of light
* f_c = carrier frequency

The model also considers:
* Satellite orbital velocity (LEO)
* Ground station location
* Elevation angle effects

Doppler is no longer a fixed or hard-coded parameter and is instead derived from physical relationships.


# QKD Model (BB84)

The QKD module implements a probabilistic simulation of the BB84 protocol. It includes:

* Random bit and basis generation
* Basis comparison and key sifting
* Intercept-resend attack modeling
* Channel noise influenced by:
  - Doppler-induced synchronization errors
  - Phase mismatch
  - Timing jitter
* QBER (Quantum Bit Error Rate) estimation
* Eavesdropping detection using a threshold-based approach

This implementation captures the logical behavior of BB84 rather than simulating quantum hardware.


# PQC Model

The PQC module models post-quantum cryptographic operations using two modes:

1. Measured mode  
   Real execution using the Open Quantum Safe (liboqs) library:

   * ML-KEM (Kyber) for key exchange  
   * ML-DSA (Dilithium) for signatures  

   Latency is measured at runtime.

2. Modelled mode  
   A fallback timing model used if liboqs is unavailable.

Measured execution is preferred when liboqs is properly installed.


# Hybrid Model

The hybrid framework combines PQC and QKD to represent a transitional secure communication architecture. It integrates:

* PQC-based session establishment
* QKD-based key generation
* Combined latency and throughput effects
* Improved security scoring
* Attack detection inherited from QKD

This model is used to evaluate a balanced approach between performance and security.


# Simulation Scenarios

Three operating conditions are defined:

* Baseline: Normal network conditions  
* Stressed: Increased load, jitter, and moderate Doppler effects  
* Extreme: High degradation with strong Doppler, loss, and traffic effects  

Each scenario modifies both network and cryptographic parameters.

The dashboard also supports **running all scenarios simultaneously** for direct comparison.


# Output Metrics

The simulator generates the following metrics:

* Session latency (ms)
* Secure throughput (Mbps)
* Key generation rate (bps)
* Quantum Bit Error Rate (QBER)
* Attack detection rate
* Security score
* Composite score

Additional physical metrics:

* Effective Doppler (Hz)
* Peak Doppler per path
* Total Doppler across path
* Radial velocity (m/s)
* Elevation angle (degrees)


# Composite Score

The composite score provides an overall performance measure. It combines:

* Security strength
* Latency efficiency
* Throughput efficiency
* Network reliability

Weights are adjusted based on different use cases such as:

* Emergency communication
* Defense / ISR
* Remote sensing distribution


# Running the Simulation

## Step 1: Create Virtual Environment

### Windows
python -m venv venv
venv\Scripts\activate

## Step 2: Install Dependencies
pip install --upgrade pip
pip install -r requirements.txt

## Run simulation CLI
python src/simulate.py --scenario baseline --runs 20
python src/simulate.py --scenario stressed --runs 20
python src/simulate.py --scenario extreme --runs 20

## Run all scenarious
python src/simulate.py --scenario all --runs 20

## Run interactive dashboard
streamlit run src/dashboard.py

## Note
Download liboqs-python from source from Github and then
activate the virtual environment then use the command
pip install . to install that into the active virtual environment