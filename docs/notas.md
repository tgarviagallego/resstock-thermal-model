los datos de radiacion solar DNI y DHI tienen en cuenta la nubosidad (ver The-National-Solar-Radiation-Data-Base_2018_Renewable-and-Sustainable-Energy.pdf)

tiene sentido que k2_north casi siempre sea 0. La irradiancia de pared es dni·max(cosθ,0) + dhi·0.5. En Texas (~30°N) una pared norte casi no recibe haz directo, así que I_north ≈ 0.5·DHI. Ese mismo término difuso está sumado en el resto de orientaciones. Por tanto, el norte no aporta información propia, sino una copia del componente común que ya llevan las otras columnas.

ver imagen para distinguir azimuth de elevacion (https://es.wikipedia.org/wiki/Acimut)

La propuesta inicial asignaba un coeficiente k2 a cada orientación de fachada y a cada cara del tejado, con la idea de que cada uno recogiera las propiedades de su superficie (área de pared y de ventana,SHGC, material). Sin embargo, una regresión solo puede atribuir un efecto a una variable si esa variable evoluciona en el tiempo de forma distinta a las demás, y aquí no ocurre. Todas las superficies comparten la radiación difusa, que en una fachada norte en Texas es prácticamente toda la radiación que recibe. Las caras de un tejado inclinado, con pendientes de 20–27°, ven el sol casi igual(correlaciones de 0.77 a 0.95), y entre el 64 % y el 82 % de su variación se puede reproducir con las columnas de las paredes. Con regresores tan parecidos, el ajuste reparte el efecto solar de forma arbitraria. Sin la restricción k ≥ 0 aparecen parejas de signo opuesto que se compensan. Con ella, el 83 % de los k2 de tejado y la mitad de los de pared quedan fijados en cero. Además, los valores cambian mucho al ajustar con dos mitades distintas del año (59 % de diferencia mediana en el tejado), y el k2 de cada fachada apenas guarda relación con su área de ventana. Agrupar en un k2 de fachada y otro de tejado no resuelve el problema, porque ambas columnas siguen correlacionadas entre 0.65 y 0.88 y el tejado acaba actuando como corrección de la forma diaria de la fachada, con estimaciones negativas en 12 de 30 edificios. Con un único k2 solar, en cambio, ningún coeficiente queda en el límite, ninguno es negativo sin restricción y la diferencia entre mitades baja al 8.5 %, a cambio de un aumento mediano del error de ajuste del 0.4 %. La información de orientación no se pierde: entra en la geometría de cada irradiancia y, más adelante, como atributo de entrada de la red neuronal, que es la que debe aprender cómo el área de ventana por fachada, el SHGC o el tipo de tejado determinan el valor de k2.

Las areas de los HPXML están en ft2. El area del objeto <Wall> en los HPXML incluye el area de las ventanas y puertas (https://openstudio-hpxml.readthedocs.io/en/latest/workflow_inputs.html#hpxml-walls)

    Warning: Missing square footage for building 101359
    Warning: Missing square footage for building 118827
    Warning: Missing square footage for building 1228
    Warning: Missing square footage for building 155955
    Warning: Missing square footage for building 167232  
    Warning: Missing square footage for building 201432
    Warning: Missing square footage for building 198129
    Warning: Missing square footage for building 198264
    Warning: Missing square footage for building 206417
    Warning: Missing square footage for building 268503
    Warning: Missing square footage for building 329488
    Warning: Missing square footage for building 350441
    Warning: Missing square footage for building 388694
    Warning: Missing square footage for building 417212
    Warning: Missing square footage for building 450358
    Warning: Missing square footage for building 468325
    Warning: Missing square footage for building 510095
    
    [1228, 101359, 118827, 155955, 167232, 198129, 198264, 201432, 206417, 268503, 329488, 350441, 388694, 417212, 450358, 468325, 510095]

los edificios 23863, 95260 y 467843 no tienen ninguna entrada para k3: no tienen carga de calefaccion ni refrigeracion (out.load.heating/cooling.energy_delivered..kbtu todo NaN), ni agua caliente ni personas (NaN), y su iluminacion y equipos son 0 todo el anyo. El regresor de k3 (calefaccion + ganancias internas - refrigeracion) es entonces identicamente cero, k3 es indeterminado (no es 0) y queda en NaN, aunque k1 y k2 si se estiman. En create_regression_coefficients.py se saltan con un aviso los edificios cuyas 6 entradas de k3 son NaN, inexistentes o 0 a la vez; un NaN en alguna de ellas por separado (p. ej. sin aire acondicionado) se trata como 0 y el edificio se mantiene. Los edificios sin k3 se eliminan de out/features/building_attributes.csv, que queda con 42825 edificios.
