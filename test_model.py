import numpy as np
from tensorflow.keras.models import load_model

# Load your trained model
model = load_model("hand_sign_model.h5")

# Dummy input (adjusted for hand landmarks)
sample_input = np.random.rand(1, 21, 2)

prediction = model.predict(sample_input)

print("Prediction:", prediction)
print("Predicted class:", prediction.argmax())