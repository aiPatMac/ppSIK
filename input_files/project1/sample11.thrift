namespace py cryptoml

struct ModelConfig {
  1: string name,
  2: i32 layers,
  3: string encryption,
  4: double accuracy
}

service CryptoService {
  ModelConfig getModel(1: string model_name)
}
