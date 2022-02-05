# Fine-Tuning
Another type of *transfer-learning* is ***Fine-Tuning***, which means we train specific layers of the neural-network, meanwhile we keep the other layers frozen, so that the patterns (weights of the network) remain the same. 

## Functional Api
In order to use fine-tuning, we should use the **Functional-Api** rather than Sequential model. Functional-Api assembles the different layers.
Here is the whole code for the fine-tuning model:

<pre>
base_model = tf.keras.applications.EfficientNetB0(include_top=False)
base_model.trainable = False

inputs = Input(shape=(224,224,3),name='input_layer')
x = base_model(inputs)

x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling_layer")(x)

outputs = Dense(10,activation='softmax')(x)

model = tf.keras.Model(inputs,outputs)
</pre>

In the below lines we use the pre-trained `EfficientNetB0` as the core of the model, however we exclude the `input layer of this model`, because we would like to add our own input_layer. Also, by setting the `base_model.trainable = False` the weights on this model will be frozen and this model will not learn from our data.

<pre>
base_model = tf.keras.applications.EfficientNetB0(include_top=False)
base_model.trainable = False
</pre>