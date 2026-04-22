# PI-GAN clustering module

## Architecture
> Model's architecture follows common 2-phase structure: Global Clustering + Decay.

### Global clustering
The core structure of this part is Graph Attention Network (GATv2Conv).
- **Input Encoder.** When nucleons' features enter module, they are passed through Input Encoder that mimics Lorentz Transformations.
- **GNN module.** GATv2Conv can process Edge Features as well as Node Feature.
    - Node Features are nucleons' features passed through the Input Encoder,
    - Edge Features are Lorentz Boosted pairwise distances in CM-frame of each pair.
- **Object Condensation Loss.** Trained on Object Condensation Loss desingned for these purposes at CERN.

Nucleons are then clustered over resulting embeddings.

### Decay Module
This model predicts the most stable nucleus for the given set of particle.

- **Data Centering.** Before going through any classification processes the data is centered. Each particle of the cluster is Lorentz Boosted to the clusters resting frame. Coordinates are also shifted to have zero mean.
- **Input Encoder.** Centered particles are then passed through input encoder to extract features from nucleons' parameters.
- **Transformer Encder Block.** Extracted features are fed through the Transformer Encoder Blocks to let particles exchange information. At the end of this block, we get new embeddings for each Nucleon.
- **Classifier.** These new embeddings are then passed into a Classification head that marks Particles as 0 (for part of the nucleus) or 1 (for just a nucleon).

