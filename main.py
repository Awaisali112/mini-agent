from abc import ABC, abstractmethod
import random

# ==============================================================
# CLASS 1: ModelConfig
# OOP Concepts: Instance Attributes, Magic Method (__repr__)
# ==============================================================
class ModelConfig:
    def __init__(self, model_name, learning_rate=0.01, epochs=10):
        # Instance Attributes
        self.model_name = model_name
        self.learning_rate = learning_rate
        self.epochs = epochs

    def __repr__(self):
        # Magic Method: returns a human-readable config string
        return f"[Config] {self.model_name} | lr={self.learning_rate} | epochs={self.epochs}"


# ==============================================================
# CLASS 2: BaseModel (Abstract Base Class)
# OOP Concepts: Abstraction (ABC), Class Attribute, Instance Attribute, Composition
# ==============================================================
class BaseModel(ABC):
    # Class Attribute: shared across all instances to track model count
    model_count = 0

    def __init__(self, config: ModelConfig):
        # Instance Attribute: each model owns its own config (Composition)
        self.config = config
        # Class Attribute update: increment every time a new model is created
        BaseModel.model_count += 1

    @abstractmethod
    def train(self, data):
        # Abstraction: forces every subclass to implement train()
        pass

    @abstractmethod
    def evaluate(self, data):
        # Abstraction: forces every subclass to implement evaluate()
        pass


# ==============================================================
# CLASS 3: LinearRegressionModel
# OOP Concepts: Single Inheritance, Method Overriding, super()
# ==============================================================
class LinearRegressionModel(BaseModel):
    def __init__(self, learning_rate=0.01, epochs=10):
        # Composition: creating a ModelConfig object owned by this model
        config = ModelConfig("LinearRegression", learning_rate, epochs)
        # super(): calling parent __init__ to handle config storage & count
        super().__init__(config)

    def train(self, data):
        # Method Overriding: custom implementation of abstract train()
        # Instance Method
        print(f"LinearRegression: Training on {len(data)} samples "
              f"for {self.config.epochs} epochs (lr={self.config.learning_rate})")

    def evaluate(self, data):
        # Method Overriding: custom implementation of abstract evaluate()
        # Instance Method: simulates an MSE evaluation metric
        mse = round(random.uniform(0.01, 0.09), 3)
        print(f"LinearRegression: Evaluation MSE = {mse}")


# ==============================================================
# CLASS 4: NeuralNetworkModel
# OOP Concepts: Single Inheritance, Method Overriding, super(), Extra Instance Attribute
# ==============================================================
class NeuralNetworkModel(BaseModel):
    def __init__(self, layers=None, learning_rate=0.001, epochs=20):
        # Instance Attribute: extra attribute specific to neural networks
        self.layers = layers if layers is not None else [64, 32, 1]
        # Composition: creating a ModelConfig object owned by this model
        config = ModelConfig("NeuralNetwork", learning_rate, epochs)
        # super(): calling parent __init__ to handle config storage & count
        super().__init__(config)

    def train(self, data):
        # Method Overriding: different training display from LinearRegression
        # Instance Method
        print(f"NeuralNetwork {self.layers}: Training on {len(data)} samples "
              f"for {self.config.epochs} epochs (lr={self.config.learning_rate})")

    def evaluate(self, data):
        # Method Overriding: uses Accuracy instead of MSE
        # Instance Method: simulates an accuracy evaluation metric
        accuracy = round(random.uniform(85.0, 98.0), 1)
        print(f"NeuralNetwork: Evaluation Accuracy = {accuracy}%")


# ==============================================================
# CLASS 5: DataLoader
# OOP Concepts: Instance Attribute, Instance Method
# ==============================================================
class DataLoader:
    def __init__(self, dataset):
        # Instance Attribute: holds the dataset
        self.dataset = dataset

    def get_data(self):
        # Instance Method: returns the stored dataset
        return self.dataset


# ==============================================================
# CLASS 6: Trainer
# OOP Concepts: Aggregation, Polymorphism, Instance Method
# ==============================================================
class Trainer:
    def __init__(self, model: BaseModel, loader: DataLoader):
        # Aggregation: Trainer receives DataLoader externally (doesn't own it)
        # Aggregation: Trainer receives BaseModel externally (doesn't own it)
        self.model = model
        self.loader = loader

    def run(self):
        # Instance Method
        # Polymorphism: run() works with ANY BaseModel subclass (LR or NN)
        print(f"\n--- Training {self.model.config.model_name} ---")
        data = self.loader.get_data()
        self.model.train(data)    # Polymorphism: calls the correct overridden train()
        self.model.evaluate(data) # Polymorphism: calls the correct overridden evaluate()


# ==============================================================
# MAIN: Entry Point
# ==============================================================
if __name__ == "__main__":
    # Create two models
    lr_model = LinearRegressionModel(learning_rate=0.01, epochs=10)
    nn_model = NeuralNetworkModel(layers=[64, 32, 1], learning_rate=0.001, epochs=20)

    # Print config using __repr__ (Magic Method)
    print(lr_model.config)
    print(nn_model.config)

    # Class Attribute: show total models created
    print(f"Models created: {BaseModel.model_count}")

    # Create a DataLoader (Aggregation — exists independently)
    loader = DataLoader(dataset=[1.2, 3.4, 2.1, 5.6, 4.3])

    # Create Trainers and run the pipeline (Polymorphism in action)
    trainer1 = Trainer(model=lr_model, loader=loader)
    trainer1.run()

    trainer2 = Trainer(model=nn_model, loader=loader)
    trainer2.run()
