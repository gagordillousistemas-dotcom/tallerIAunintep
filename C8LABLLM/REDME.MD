
1 Análisis general del código
El script usa PyTorch para mostrar la evolución desde las redes recurrentes por diferentes técnicas que buscan eficiencia en los modelos de lenguaje, se ejecuta con datos aleatorios e ilustra propiedades matemáticas y dimensiones, importante mencionar que no se entrena ningún módelo

Como tal el codigo ejecuta tres funciones ejemplo_desvanecimiento_rnn(), ejemplo_atencion_paralela() y ejemplo_eficiencia_computacional(), a su vez tambien implementa la auto-atención multicabeza con la clase MultiHeadAttention y añade una adapatación de bajo rango a una capa líneal con la clase  LoRALinear.

2 Objetivos planteados
Ejemplo 1: desvanecimiento del gradiente en RNN
Una RNN procesa la secuencia paso a paso y resume el pasado en un estado oculto, donde para aprender, el error se propaga hacia atrás en el tiempo, lo que se llama técnicamente como Backpropagation. 

Si estos factores reducen la magnitud en cada paso, el producto decrece de forma exponencial. Como resultado, las primeras entradas casi no influyen en el aprendizaje. En el código se crea una secuencia de 100 pasos, calcula una pérdida que depende solo del último estado y mide el gradiente respecto a las entradas en $t = 0$, $50$ y $99$. Al ejecutar el programa mostró 0.00000000 en $t = 0$ y $t = 50$, y 1.99276447 en $t = 99$. Si repito los valores cambian en cada ejecución porque no se fijó una semilla, para ello guarde pantallazo de los valores descritos en los tres momentos de t.

Ejemplo 2: auto-atención multicabeza
La auto-atención permite que cada elemento consulte directamente a todos los demás, cada entrada se proyecta en tres vectores. Luego en el código se procesa 32 secuencias de 512 tokens, con dmodel = 768 y 12 cabezas de 64 dimensiones cada una. La entrada y la salida tienen forma (32, 512, 768).

Ejemplo 3: FlashAttention
La atención tradicional guarda en la memoria de la GPU una matriz de 1024x1024, donde se calcula la atención por bloques en la memoria rápida del chip, sin escribir la matriz completa en la memoria global. Es una atención exacta que reduce las transferencias y la memoria adicional a un crecimiento lineal. El número de operaciones sigue siendo cuadrático. En el código se llama a F.scaled_dot_product_attention con secuencias de 1024 posiciones. Esta función elige la implementación según el hardware y el tipo de dato.

Ejemplo 3: LoRA
En lugar de actualizar toda la matriz de pesos la congela y aprende una corrección formada por dos matrices pequeñas. Aquí $A$ es de tamaño $4096 \times 8$ y $B$ de $8 \times 4096$. Como $B$ inicia en cero, la capa adaptada se comporta al comienzo igual que la original.

Resultado

Método  Parámetros entrenables
Ajuste fino completo de la capa  16.781.312 
LoRA ($r = 8$)  65.536 
Reducción  99,61 % 

La conclusión del código exagera al decir que el esfuerzo computacional baja más del 99 %. Lo que baja en ese porcentaje son los parámetros entrenables de la capa. El cálculo sigue pasando por la matriz original, que también debe estar en memoria. El ahorro real está sobre todo en los gradientes y el estado del optimizador.

Conclusiones
El laboratorio conecta tres ideas: las RNN tienen dificultad para aprender dependencias largas, la auto-atención conecta directamente todas las posiciones a cambio de un costo cuadrático, y técnicas como FlashAttention y LoRA ayudan a manejar los costos de los modelos grandes. 
