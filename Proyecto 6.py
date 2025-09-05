#!/usr/bin/env python
# coding: utf-8

# ¡Hola, Luis!
# 
# Mi nombre es Tonatiuh Cruz. Me complace revisar tu proyecto hoy.
# 
# Al identificar cualquier error inicialmente, simplemente los destacaré. Te animo a localizar y abordar los problemas de forma independiente como parte de tu preparación para un rol como data-scientist. En un entorno profesional, tu líder de equipo seguiría un enfoque similar. Si encuentras la tarea desafiante, proporcionaré una pista más específica en la próxima iteración.
# 
# Encontrarás mis comentarios a continuación - **por favor no los muevas, modifiques o elimines**.
# 
# Puedes encontrar mis comentarios en cajas verdes, amarillas o rojas como esta:
# 
# <div class="alert alert-block alert-success">
# <b>Comentario del revisor</b> <a class="tocSkip"></a>
# 
# Éxito. Todo está hecho correctamente.
# </div>
# 
# <div class="alert alert-block alert-warning">
# <b>Comentario del revisor</b> <a class="tocSkip"></a>
# 
# Observaciones. Algunas recomendaciones.
# </div>
# 
# <div class="alert alert-block alert-danger">
# <b>Comentario del revisor</b> <a class="tocSkip"></a>
# 
# Necesita corrección. El bloque requiere algunas correcciones. El trabajo no puede ser aceptado con comentarios en rojo.
# </div>
# 
# Puedes responderme utilizando esto:
# 
# <div class="alert alert-block alert-info">

# <div class="alert alert-block alert-success">
# <b>Resumen de la revisión 1</b> <a class="tocSkip"></a>
# 
# Hola Luis! Has hecho un excelente trabajo con los ajustes, cada vez más cercas de convertirte en un cientifico de datos. Realizaste la carga de bases, su análisis inicial, sus ajustes, un análisis de algunos variables conmplementado con gráficas y el desarrollo de las pruebas de hipótesis. Solamente te dejo algunos comentarios para complementar el análisis. 
# 
# Sigue con el excelente trabajo!
# </div>

# In[1]:


# Se Cargo las librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import scipy.stats as st
import math as mt


# In[2]:


# Se Cargo los archivos de datos del DataFrame
games = pd.read_csv("/datasets/games.csv")


# <div class="alert alert-block alert-success">
# <b>Comentario del revisor:</b> <a class="tocSkip"></a>
#     
# Has realizado un excelente trabajo al importar los datos y las bibliotecas necesarias.
# </div>

# In[3]:


# Reemplaza los nombres de las columnas (ponlos en minúsculas).
games.columns = games.columns.str.lower()
games.head(10)


# In[4]:


# Convierte los datos en los tipos necesarios.


games['year_of_release'] = games['year_of_release'].apply(lambda x: str(int(x)) if x.is_integer() else str(x).rstrip('0').rstrip('.'))


print("DataFrame después de eliminar los decimales (convertir a entero):")
print(games)


# # Describe las columnas en las que los tipos de datos han sido cambiados y explica por qué
#  r= nombres de las columnas se modificaron algunas letras a minusculas, se pueden cambiar datos por diversas razones, ya sea por operaciones de conversión explícita, manipulación de valores o procesamiento de datos, en esta ocasion de la columna 'year_of_release' eliminamos los decimales y queda solo el año libre, de float a int
# 

# In[5]:


original_dtypes = games.dtypes
print(original_dtypes)


# In[6]:


# Si es necesario, elige la manera de tratar los valores ausentes:
games_cleaned = games.dropna(axis=1)
print(games_cleaned)


# In[7]:


# Si es necesario, elige la manera de tratar los valores ausentes:
games_filled = games.fillna(0)
print(games_filled)


# In[8]:


# Si es necesario, elige la manera de tratar los valores ausentes:
games_filled = games.fillna('')
print(games_filled)


# # Explica por qué rellenaste los valores ausentes como lo hiciste o por qué decidiste dejarlos en blanco.
# 
# r = en este ejercicio hicimos varias pruebas, podemos eliminar columnas o filas en especifico donde se ubica algun valor ausente (NaN) utilizando 'dropna()', tambien podemos utilizar 'fillna()' el cual elimina el valor ausente y lo sustituye por algun dato en especifico, o tambien utilizando 'fillna()' fillna('') para reemplazar los NaN por cadenas vacías en todas las columnas o en columnas específicas, rellenamos los valores ausentes para que sea el dataframe mas consistente y no contengan valores faltantes que puedan interferir con el análisis.

# # ¿Por qué crees que los valores están ausentes? Brinda explicaciones posibles.
# 
# r = Los valores ausentes pueden ocurrir cuando los datos no se recopilaron en su totalidad, tambien pueden ser el resultado de errores de captura o de importación de los datos, en algunos casos, los datos ausentes ocurren porque alguien olvidó ingresar el valor o porque la información nunca estuvo disponible, otra cosa tambien puede ser que la información no es relevante para algunas instancias o categorías dentro de un conjunto de datos, para conclusion en general los valores ausentes pueden ser el resultado de múltiples factorescomo la falta de información, errores de captura, valores no relevantes para ciertas instancias, o valores temporales como "TBD"

# # Presta atención a la abreviatura TBD: significa "to be determined" (a determinar). Especifica cómo piensas manejar estos casos.
# 
# r = significa que el valor aún no se ha establecido o no es conocido. Es importante decidir cómo manejar estos valores, especialmente si están presentes en columnas que afectan los análisis o modelos de predicción.
# 
# Si consideramos que "TBD" representa alguna información faltante y decidimos tratarlo como un valor nulo, podemos reemplazarlo por NaN, en algunos casos, es posible que quieramos rellenar los valores "TBD" con un valor específico en lugar de dejarlos como NaN, por ejemplo, podrías rellenar "TBD" con un valor en especifico como 0, "desconocido", la media o mediana de la columna, tambie podemos dejar "TBD" y filtrarlo más tarde, i prefierimos no modificar el valor en el momento y realizar el filtrado o imputación después.

# In[9]:


# Calcula las ventas totales (la suma de las ventas en todas las regiones) para cada juego y coloca estos valores en una columna separada.
games['total_sales'] = games[['na_sales', 'eu_sales', 'jp_sales', 'other_sales']].sum(axis=1)
print(games)


# In[10]:


#  análisis de valores nulos de la variable de scores

games['critic_score'].isnull().sum()


# In[11]:


games['critic_score'].isnull().mean() * 100


# In[12]:


games['critic_score'].describe()


# In[13]:


games[games['critic_score'].isnull()]


# In[14]:


games['user_score'].isnull().sum()


# In[15]:


games['user_score'].isnull().mean() * 100


# In[16]:


games['user_score'].describe()


# In[17]:


games[games['user_score'].isnull()]


# In[18]:


sns.heatmap(games.isnull(), cbar=False, cmap='viridis')
plt.title('Null Values Heatmap')
plt.show()


# <div class="alert alert-block alert-danger">
# <b>Comentario del revisor:</b> <a class="tocSkip"></a>
#     
# Hola! Muy buen trabajo en la sección, ajustaste los nombres de las columnas a minúsculas con el uso de la función str.lower(), cambiaste el tipo de variable de la base de datos y muy buen trabajo con la suma de todas las ventas, solamente recuerda considerar other_sales. 
# 
# 
# Solamente recuerda realizar un análisis de valores nulos de la variable de scores
# 
# 

# <div class="alert alert-block alert-success">
# <b>Comentario del revisor:</b> <a class="tocSkip"></a>
#     
# Has realizado un excelente trabajo con el ajuste!

# In[19]:


# Mira cuántos juegos fueron lanzados en diferentes años. ¿Son significativos los datos de cada período?  r= entre los años 2011 a 2011 hubo un crecimiento esponencial el el lanzamiento de nuevos video juegos

games_per_year = games.groupby('year_of_release').size().reset_index(name='number_of_games')
print(games_per_year)


# In[20]:


# Observa cómo varían las ventas de una plataforma a otra. Elige las plataformas con las mayores ventas totales y construye una distribución basada en los datos de cada año. Busca las plataformas que solían ser populares pero que ahora no tienen ventas. ¿Cuánto tardan generalmente las nuevas plataformas en aparecer y las antiguas en desaparecer?

platform_sales = games.groupby('platform')['total_sales'].sum().reset_index()
platform_sales = platform_sales.sort_values(by='total_sales', ascending=False)
print(platform_sales)


# In[21]:


top_plataformas = platform_sales.head(5)['platform'].tolist()

df_top_plataformas = games[games['platform'].isin(top_plataformas)]

sales_per_year = df_top_plataformas.groupby(['year_of_release', 'platform'])['total_sales'].sum().reset_index()

plt.figure(figsize=(10, 6))
for plataforma in top_plataformas:
    plataforma_data = sales_per_year[sales_per_year['platform'] == plataforma]
    plt.plot(plataforma_data['year_of_release'], plataforma_data['total_sales'], label=plataforma)

plt.title('Sales Distribution by Year of the Most Popular Platforms')
plt.xlabel('Age')
plt.ylabel('totalsales (millons)')
plt.legend()
plt.grid(True)
plt.show()


# <div class="alert alert-block alert-success">
# <b>Comentario del revisor:</b> <a class="tocSkip"></a>
#     
# Gran trabajo, esta gráfica nos ayuda a entender el comportamiento del mercado de videojuegos en el tiempo
# 
# 
# 
# 

# In[22]:


recent_sales_per_year = sales_per_year[sales_per_year['total_sales'] > 0]

inactive_platforms = games[~games['platform'].isin(recent_sales_per_year['platform'].unique())]

print(inactive_platforms[['platform']].drop_duplicates())


# In[23]:


# Determina para qué período debes tomar datos. Para hacerlo mira tus respuestas a las preguntas anteriores. Los datos deberían permitirte construir un modelo para 2017.
games['year_of_release'] = pd.to_numeric(games['year_of_release'], errors='coerce')
games = games[games['year_of_release'] <= 2017]
print(games)


# In[24]:


games['platform_age'] = 2017 - games['year_of_release']

print(games)


# In[25]:


X = games[['platform_age']]


y = games['platform_age']


# In[26]:


from sklearn.model_selection import train_test_split

# Dividir los datos en conjunto de entrenamiento y prueba (80% entrenamiento, 20% prueba)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Ver las formas de los conjuntos de datos
print(X_train.shape, X_test.shape)


# In[27]:


from sklearn.linear_model import LinearRegression

# Crear el modelo de regresión lineal
model = LinearRegression()

# Entrenar el modelo con los datos de entrenamiento
model.fit(X_train, y_train)


# In[28]:


from sklearn.metrics import mean_squared_error

# Hacer predicciones con los datos de prueba
y_pred = model.predict(X_test)

# Evaluar el modelo utilizando el error cuadrático medio
mse = mean_squared_error(y_test, y_pred)
print(f"Mean square error (MSE): {mse}")


# In[29]:


plt.scatter(X_test, y_test, color='blue', label='Actual sales')
plt.plot(X_test, y_pred, color='red', label='Predicted sales')
plt.title('Total Platform Sales Prediction in 2017')
plt.xlabel('Platform Age')
plt.ylabel('Total Sales (millions)')
plt.legend()
plt.grid(True)
plt.show()


# In[30]:


# Trabaja solo con los datos que consideras relevantes. Ignora los datos de años anteriores.

games_relevante = games[games['year_of_release'] == 2017]

print(games_relevante)


# In[31]:


# ¿Qué plataformas son líderes en ventas? ¿Cuáles crecen y cuáles se reducen? Elige varias plataformas potencialmente rentables.
   
sales_by_platform = games.groupby('platform')['total_sales'].sum().reset_index()
sales_by_platform = sales_by_platform.sort_values(by='total_sales', ascending=False)
print(sales_by_platform)


# In[32]:


sales_by_platform = games.groupby(['platform', 'year_of_release'])['total_sales'].sum().reset_index()

print(sales_by_platform)


# In[33]:


plt.figure(figsize=(10, 6))

for platform in sales_per_year['platform'].unique():
    platform_data = sales_per_year[sales_per_year['platform'] == platform]
    plt.plot(platform_data['year_of_release'], platform_data['total_sales'], label=platform)

plt.title('Total Platform Sales Prediction in 2017')
plt.xlabel('Platform Age')
plt.ylabel('Total Sales (millions)')
plt.legend()
plt.grid(True)
plt.show()


# In[34]:


growing_platforms =sales_per_year[sales_per_year.groupby('platform')['total_sales'].transform('diff') > 0]

growing_platforms =growing_platforms['platform'].unique()

print("Plataformas en crecimiento:")
print(growing_platforms)


# In[35]:


# Crea un diagrama de caja para las ventas globales de todos los juegos, desglosados por plataforma. ¿Son significativas las diferencias en las ventas? ¿Qué sucede con las ventas promedio en varias plataformas? Describe tus hallazgos.
plt.figure(figsize=(10, 6))

sns.boxplot(x='platform', y='total_sales', data=games, palette='Set2')

plt.title('Global Sales Distribution by Platform', fontsize=16)
plt.xlabel('platform', fontsize=12)
plt.ylabel('Total Sales (millions)', fontsize=12)

plt.show()


# <div class="alert alert-block alert-warning">
#     <b>Comentario del revisor</b> <a class="tocSkip"></a>
#     
# Muy buen trabajo con el desarrollo de la gráfica de cajas, este tipo de gráficos nos ayuda a comparar resultados de manera precisa. Solamente recuerda que los graficos de box-plot nos ayudan a identificar outliers que posteriomente en el desarrollo de las pruebas de hipótesis nos servirían eliminar para que no puedan sesgar nuestros resultados. 
# </div>

# # ¿Qué sucede con las ventas promedio en varias plataformas? Describe tus hallazgos.
# 
# Algunas plataformas contienen ventas concentradas esto indica que las ventas están todas concentradas alrededor de la mediana, lo que significa que la mayoría de los juegos vendidos en esa plataforma tienen un rendimiento similar. Hay algunas plataformas que tienen valores fuera de los barras esto significa que pueden tener juegos que tienen un rendimiento mayormente alto en comparación con otros, esto significa que algunos de los juegos tuvieron mas exito que otros, en algunas plataformas se observan las barras mas anchas o largas lo que esto significa que hay una mayor variabilidad en las ventas esto es por el exito que tuvieron algunos juegos al ser lanzados, mientras que otros no tuvieron un rendimiento tan bueno.

# In[36]:


# Mira cómo las reseñas de usuarios y profesionales afectan las ventas de una plataforma popular (tu elección). Crea un gráfico de dispersión y calcula la correlación entre las reseñas y las ventas. Saca conclusiones.
plt.figure(figsize=(8, 6))

sns.scatterplot(x='critic_score', y='total_sales', data=games, color='blue')

plt.title('Scatter Chart between Reviews and Total Sales', fontsize=16)
plt.xlabel('critic_score (%)', fontsize=12)
plt.ylabel('total_sales', fontsize=12)

plt.show()


# <div class="alert alert-block alert-success">
#     <b>Comentario del revisor</b> <a class="tocSkip"></a>
#     
# Excelente forma de analizar la relación entre las ventas y las score

# # conclusiones
# 
# r = Si las reseñas de los usuarios tienen una mayor valor en comparacion con las ventas con las ventas, esto pdria decir que las opiniones de la gente en general tienen más peso en la decisión de compra que las reseñas de los profesionales, si las opinion o reseña de los profesionales tienen una mayor valor, podría indicar que los críticos tienen una influencia más significativa sobre las ventas, posiblemente debido a la visibilidad que reciben en medios especializados, este ejercicio demuestra cómo puedes usar gráficos de dispersión y calcular correlaciones para analizar la relación entre reseñas de usuarios, profesionales y ventas, en función de los resultados, puedes tomar decisiones informadas sobre la importancia relativa de diferentes tipos de reseñas para los productos que estás analizando.

# # Teniendo en cuenta tus conclusiones compara las ventas de los mismos juegos en otras plataformas.
# 
# r= existe una gran diferencia en ventas de jugos mas actuales como el WII, NES, GB tienen un auge en ventas a comparacion de otros, depende tambien de la region en donde se oferten estas plataformas

# # Echa un vistazo a la distribución general de los juegos por género. ¿Qué se puede decir de los géneros más rentables? ¿Puedes generalizar acerca de los géneros con ventas altas y bajas
# 
# r = los juegos con genero deportivo son los mas rentables en las regiones en cuestion, la region norteamericana tiene un alsa en compras de este tipo de video juegos, super mario bros de los jeugo mas rentables, juego belicos tambien de los mas virales, en ventas bajas el genero son los juegos de accion y aventuras, tienen un declive algunos pueden ser de años reciente y algunos mas antiguos

# # Las cinco plataformas principales. Describe las variaciones en sus cuotas de mercado de una región a otra.

# In[37]:


total_sales_by_region = {
    'na_sales': games['na_sales'].sum(),
    'eu_sales': games['eu_sales'].sum(),
    'jp_sales': games['jp_sales'].sum(),
    'other_sales': games['other_sales'].sum()
}

games['na_market_share'] = games['na_sales'] / total_sales_by_region['na_sales']
games['eu_market_share'] = games['eu_sales'] / total_sales_by_region['eu_sales']
games['jp_market_share'] = games['jp_sales'] / total_sales_by_region['jp_sales']
games['other_market_share'] = games['other_sales'] / total_sales_by_region['other_sales']


print(games[['platform', 'na_market_share', 'eu_market_share', 'jp_market_share', 'other_market_share']])


# In[38]:


total_sales_by_platform = games.groupby('platform')['total_sales'].sum().reset_index()

total_sales_by_platform = total_sales_by_platform.sort_values(by='total_sales', ascending=False)

top_5_plataformas = total_sales_by_platform.head(5)['platform'].tolist()

games_top_5 = games[games['platform'].isin(top_5_plataformas)]

print(games_top_5)


# # Los cinco géneros principales. Explica la diferencia.
# 
# r = los generos de SPORTS en deportes son los mas comerciales en las diferentes regiones del mundo, tal vez esto se deve al marketing mundial referido hacia los deportes, por eso a crecido en venta,; los juegos de la plataforma nintendo son antiguos pero los consumidores siguen adquiriendolos tal vez por su diniamica sencilla de juego, tradicion o nuevos graficos, las nuevas versiones de Uper mario bros tienen retos nuevos que ganchan a los profesionales a seguir con este mismo,; generos de la velocidad en juegos de carreras, hay una gran variedas de estos los cuales tienen grandes graficos y retos dentro de los mismos los cuales son muy atractivos para los conumidores

# # Si las clasificaciones de ESRB afectan a las ventas en regiones individuales.

# In[39]:


games = games.dropna(subset=['rating', 'na_sales', 'eu_sales', 'jp_sales'])
print(games['rating'].value_counts())


# In[40]:


regional_sales = games.groupby('rating')[['na_sales', 'eu_sales', 'jp_sales']].sum().reset_index()
games = games.dropna(subset=['rating'])

regional_sales.set_index('rating').plot(kind='bar', figsize=(10,6))
plt.title('Sales by Region according to ESRB Classification')
plt.ylabel('Sales (millions)')
plt.xlabel('ESRB Classification')
plt.legend(title='Region')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# In[41]:


m_sales = games[games['rating'] == 'M']['na_sales']
e_sales = games[games['rating'] == 'E']['na_sales']
t_stat, p_val = stats.ttest_ind(m_sales, e_sales, equal_var=False)

print(f"t = {t_stat:.3f}, p = {p_val:.3f}")


# In[42]:


# Las calificaciones promedio de los usuarios para las plataformas Xbox One y PC son las mismas.

xbox_scores = games[(games['platform'] == 'XOne')]['user_score'].dropna()
pc_scores = games[(games['platform'] == 'PC')]['user_score'].dropna()

xbox_scores = pd.to_numeric(xbox_scores, errors='coerce').dropna()
pc_scores = pd.to_numeric(pc_scores, errors='coerce').dropna()

t_stat, p_value = stats.ttest_ind(xbox_scores, pc_scores, equal_var=False)

print(f"T-statistic: {t_stat}")
print(f"P-value: {p_value}")

if p_value < 0.05:
    print("Hay una diferencia en las calificaciones promedio")
else:
    print("No hay una diferencia en las calificaciones promedio")


# In[43]:


# ingreso la funcion: levene(xbox_scores, pc_scores)


xbox_scores = games[games['platform'] == 'XOne']['user_score'].dropna()
pc_scores = games[games['platform'] == 'PC']['user_score'].dropna()

xbox_scores = pd.to_numeric(xbox_scores, errors='coerce').dropna()
pc_scores = pd.to_numeric(pc_scores, errors='coerce').dropna()

levene_stat, levene_p = stats.levene(xbox_scores, pc_scores)
print(f"Levene test p-value: {levene_p}")

equal_var = True if levene_p > 0.05 else False


t_stat, p_value = stats.ttest_ind(xbox_scores, pc_scores, equal_var=equal_var)

print(f"\nT-statistic: {t_stat}")
print(f"P-value: {p_value}")

if p_value < 0.05:
    print("Hay una diferencia en las calificaciones promedio")
else:
    print("No hay una diferencia en las calificaciones promedio")


# In[44]:


#  Las calificaciones promedio de los usuarios para los géneros de Acción y Deportes son diferentes.

action_scores = games[(games['genre'] == 'Action')]['user_score'].dropna()
sports_scores = games[(games['genre'] == 'Sports')]['user_score'].dropna()

action_scores = pd.to_numeric(action_scores, errors='coerce').dropna()
sports_scores = pd.to_numeric(sports_scores, errors='coerce').dropna()

t_stat, p_value = stats.ttest_ind(action_scores, sports_scores, equal_var=False)

print(f"T-statistic: {t_stat}")
print(f"P-value: {p_value}")

if p_value < 0.05:
    print("Las calificaciones promedio de Acción y Deportes son diferentes")
else:
    print("No hay una diferencia entre las calificaciones promedio de Acción y Deportes")


# In[45]:


# ingreso la funcion: levene(xbox_scores, pc_scores)

action_scores = games[games['genre'] == 'Action']['user_score'].dropna()
sports_scores = games[games['genre'] == 'Sports']['user_score'].dropna()

action_scores = pd.to_numeric(action_scores, errors='coerce').dropna()
sports_scores = pd.to_numeric(sports_scores, errors='coerce').dropna()

levene_stat, levene_p = stats.levene(action_scores, sports_scores)
print(f"Levene test p-value: {levene_p}")

equal_var = True if levene_p > 0.05 else False

t_stat, p_value = stats.ttest_ind(action_scores, sports_scores, equal_var=equal_var)

print(f"\nT-statistic: {t_stat}")
print(f"P-value: {p_value}")

if p_value < 0.05:
    print("Las calificaciones promedio de Acción y Deportes son diferentes")
else:
    print("No hay una diferencia entre las calificaciones promedio de Acción y Deportes")


# In[46]:


# Establece tu mismo el valor de umbral alfa.

alfa = 0.05 

action_scores = games[games['genre'] == 'Action']['user_score']
sports_scores = games[games['genre'] == 'Sports']['user_score']

action_scores_clean = pd.to_numeric(action_scores, errors='coerce').dropna()
sports_scores_clean = pd.to_numeric(sports_scores, errors='coerce').dropna()

t_stat, p_value = stats.ttest_ind(action_scores_clean, sports_scores_clean, equal_var=False)

print(f"T-statistic: {t_stat:.4f}")
print(f"P-value: {p_value:.4f}")
print(f"Nivel de significancia (alfa): {alfa}")

if p_value < alfa:
    print("Hay una diferencia en las calificaciones promedio entre Acción y Deportes")
else:
    print("No hay una diferencia en las calificaciones promedio entre Acción y Deportes")


# In[47]:


# ingreso la funcion: levene(xbox_scores, pc_scores)

alfa = 0.05

action_scores = games[games['genre'] == 'Action']['user_score']
sports_scores = games[games['genre'] == 'Sports']['user_score']

action_scores_clean = pd.to_numeric(action_scores, errors='coerce').dropna()
sports_scores_clean = pd.to_numeric(sports_scores, errors='coerce').dropna()

levene_stat, levene_p = stats.levene(action_scores_clean, sports_scores_clean)
print(f"Levene test p-value: {levene_p:.4f}")

equal_var = True if levene_p > alfa else False

t_stat, p_value = stats.ttest_ind(action_scores_clean, sports_scores_clean, equal_var=equal_var)

print(f"T-statistic: {t_stat:.4f}")
print(f"P-value: {p_value:.4f}")
print(f"Nivel de significancia (alfa): {alfa}")

if p_value < alfa:
    print("Hay una diferencia en las calificaciones promedio entre Acción y Deportes")
else:
    print("No hay una diferencia en las calificaciones promedio entre Acción y Deportes")


#  <div class="alert alert-block alert-danger">
# <b>Comentario revisor</b> <a class="tocSkip"></a>
# 
# Para estas pruebas te recomiendo hacer una prueba de  Levene  para mostrar si las varianzas son iguales y agregarlo dentro de la función. Actualmente lo colocar como equal_var=False. Para esto, primero debes calcular las varianzas para cada uno de las plataformas y en un segundo tiempo debes de hacer uso de la siguiente función: 
#     
#     levene(xbox_scores, pc_scores)
#     
# Adoptaremos un nivel de significancia de 0.05; si el valor p resultante es mayor a 0.05, no podemos rechazar la hipótesis nula, y si es menor a 0.05, rechazamos la hipótesis nula, indicando que las varianzas no son iguales. 
#     
# Solamente recuerda que la prueba de levene no es sustituto a la prueba de st.ttest_ind, más bien es complemento para saber que colocar dentro del elemento "equal_var". En este caso como rechazamos la hipótesis de varianzas iguales debemos de colocar False. Es por eso que para terminar la prueba debes de realizar la prueba de st.ttest_ind considernado el resultado de la prueba realizada de levene    
# </div>

# <div class="alert alert-block alert-success">
# <b>Comentario del revisor:</b> <a class="tocSkip"></a>
#     
# Has realizado un excelente trabajo con el ajuste!

#  # Cómo formulaste las hipótesis nula y alternativa
# 
# r= para formular las hipotesis es algo importante porque cuando hacemos por ejemplo una prueba estadística como la t-test en Jupyter se haria de la siguiente forma:
# 
# Hipótesis nula (H₀):
# Las calificaciones promedio de los usuarios para los géneros Acción y Deportes son iguales.
# Matemáticamente:
# H₀: μ₁ = μ₂
# 
# Hipótesis alternativa (H₁):
# Las calificaciones promedio de los usuarios para los géneros Acción y Deportes son diferentes.
# Matemáticamente:
# H₁: μ₁ ≠ μ₂
# 
# #Hipótesis nula (H₀): La media de las calificaciones de Action es igual a la de Sports (μ₁ = μ₂)
# #Hipótesis alternativa (H₁): Las medias son diferentes (μ₁ ≠ μ₂)
# #Nivel de significancia (alfa): 0.05
# 
# Después de correr la prueba t, se puede interpretar el resultado así:
# 
# Si el p-value < alfa, rechazas la hipótesis nula → hay diferencia significativa.
# 
# Si el p-value ≥ alfa, no rechazas la hipótesis nula → no hay evidencia de diferencia.

# # Qué criterio utilizaste para probar las hipótesis y por qué.
# 
# r = el criterio principal que utilicé fue el valor p (p-value), que es el estándar más común en pruebas estadísticas, el p-value nos indica la probabilidad de observar los datos actuales si la hipótesis nula fuera cierta, si esa probabilidad es muy baja (menor que alfa), entonces los datos no apoyan la hipótesis nula, y la rechazamos, es una forma de decidir si las diferencias observadas son estadísticamente significativas o si podrían haberse dado por azar.

# # Escribe una conclusión general
# 
# r = este conjunto de datos nos proporciono una visión muy amplia sobre la industria de los videojuegos, que incluye información sobre títulos, géneros, plataformas, puntuaciones de usuarios y las criticas, y años de lanzamiento, a través del análisis y la expolracion de estos datos, fuimos identificando patrones claves que ofrecen información relevante para desarrolladores, publicadores y consumidores.
# Algunos importantes hallazgo fueron:
# Se observan diferencias grandes en las calificaciones otorgadas por los usuarios según el género del videojuego, lo que refleja variaciones en las preferencias del público, algunas plataformas, como PlayStation o PC, presentaron una mayor concentración de juegos con altas puntuaciones, lo cual puede deberse al contenido del mismo como su calidad del diseño o a la gran cantidad de usuarios activos, la distribución de lanzamientos a lo largo del tiempo permite identificar tendencias de mercado, incluyendo años con mayor actividad en la industria, las calificaciones de los usuarios y los críticos, aunque relacionadas, pueden diferir significativamente en algunos géneros o títulos, lo que resalta la importancia de considerar ambas perspectivas.
# Este análisis nos permitio obtener una comprensión más amplia de como se comportan los consumidores y del rendimiento de los juegos, apoyando la toma de decisiones estratégicas basadas en datos dentro del mundo del desarrollo y comercialización de videojuegos.
