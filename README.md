# Detector de objetos com câmera frontal

Aplicativo .NET MAUI que analisa continuamente imagens da câmera frontal e desenha caixas, rótulos e confiança sobre a prévia. A inferência é executada no próprio dispositivo, sem enviar imagens para a internet. O controle **Pausa entre quadros** ajusta o intervalo adicional entre análises de 0 a 2000 ms; a frequência final também depende do tempo de captura e do desempenho do aparelho.

## Executar

Instale o SDK .NET 10 e as workloads MAUI para a plataforma desejada. Abra o projeto no Visual Studio ou execute, por exemplo, `dotnet build -f net10.0-android`. O Android 7.0 (API 24) ou superior é necessário. Execute em um dispositivo com câmera frontal e conceda a permissão solicitada. No Windows, a câmera deve ser identificada pelo sistema como frontal; webcams sem indicação de posição não são selecionadas. iOS e Mac Catalyst exigem um Mac para compilação e implantação.

O modelo YOLOv8n quantizado (aproximadamente 12 MiB) está incluído em `Resources/Raw` e não precisa ser baixado durante a execução. O processamento pode ser lento em dispositivos móveis.

## Fazer upload do app Android em Debug

Conecte um aparelho Android com a depuração USB habilitada e autorizada, ou inicie um emulador. Na raiz do projeto, restaure as workloads e execute:

```shell
dotnet workload restore
dotnet build AppMAUIRobot.csproj -f net10.0-android -c Debug -t:Run
```

O alvo `Run` compila, faz o upload/instalação no dispositivo e inicia o app usando o **Fast Deployment** do modo `Debug`. Para esse fluxo, prefira `-t:Run` em vez de instalar manualmente o APK Debug: o Fast Deployment mantém assemblies separados do APK, e a instalação isolada do pacote pode impedir que o app inicie.

Esse procedimento é destinado a desenvolvimento e testes. Para distribuição externa ou publicação na Google Play, use uma configuração `Release` com assinatura própria; não distribua a chave nem a senha no repositório.

## Modelo

O modelo é [YOLOv8n](https://huggingface.co/AXERA-TECH/YOLOv8), versão ONNX do detector YOLOv8 treinado no COCO. O arquivo incluído é `yolov8n-axera.onnx`, na revisão `067af99c316c0395d8eda287f5a627f99e13e5db`, SHA-256 `3e006d4f9b2b77b0b1846cf8104f9de620419dfa3ab63d651426ab25e50444aa`. O cartão do repositório declara licença MIT; o modelo-base YOLOv8 também está associado à licença AGPL-3.0, portanto confira os termos aplicáveis antes de redistribuir o app ou o modelo. O limiar de confiança é 45%, com supressão de caixas duplicadas; o modelo pode deixar de reconhecer objetos ou gerar falsos positivos.