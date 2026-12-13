# Detector facial com câmera frontal

Aplicativo .NET MAUI que analisa continuamente imagens da câmera frontal e desenha a caixa do rosto, a direção estimada e uma seta sobre a prévia. A inferência é executada no próprio dispositivo, sem enviar imagens para a internet. O controle **Pausa entre quadros** ajusta o intervalo adicional entre análises de 0 a 2000 ms; a frequência final também depende do tempo de captura e do desempenho do aparelho.

## Executar

Instale o SDK .NET 10 e as workloads MAUI para a plataforma desejada. Abra o projeto no Visual Studio ou execute, por exemplo, `dotnet build -f net10.0-android`. O Android 7.0 (API 24) ou superior é necessário. Execute em um dispositivo com câmera frontal e conceda a permissão solicitada. No Windows, a câmera deve ser identificada pelo sistema como frontal; webcams sem indicação de posição não são selecionadas. iOS e Mac Catalyst exigem um Mac para compilação e implantação.

O modelo SCRFD 2.5G com cinco pontos faciais (aproximadamente 3,2 MiB) está incluído em `Resources/Raw` e não precisa ser baixado durante a execução. Quando o rosto está aproximadamente de frente, o aplicativo mostra o rótulo **frente** e um círculo azul; nas demais direções, mostra uma seta. A direção é estimada geometricamente a partir dos olhos, nariz e boca; não mede a direção do olhar nem é uma medição precisa de pose 3D. O processamento pode ser lento em dispositivos móveis.

## Fazer upload do app Android em Debug

Conecte um aparelho Android com a depuração USB habilitada e autorizada, ou inicie um emulador. Na raiz do projeto, restaure as workloads e execute:

```shell
dotnet workload restore
dotnet build AppMAUIRobot.csproj -f net10.0-android -c Debug -t:Run
```

O alvo `Run` compila, faz o upload/instalação no dispositivo e inicia o app usando o **Fast Deployment** do modo `Debug`. Para esse fluxo, prefira `-t:Run` em vez de instalar manualmente o APK Debug: o Fast Deployment mantém assemblies separados do APK, e a instalação isolada do pacote pode impedir que o app inicie.

Esse procedimento é destinado a desenvolvimento e testes. Para distribuição externa ou publicação na Google Play, use uma configuração `Release` com assinatura própria; não distribua a chave nem a senha no repositório.

## Modelo facial

O modelo é [SCRFD face detection ONNX](https://huggingface.co/RuteNL/SCRFD-face-detection-ONNX), arquivo `2.5g_bnkps.onnx`. Ele retorna caixas e cinco pontos faciais, usados para calcular a direção relativa do rosto. O cartão do modelo informa licença Apache 2.0 e desempenho de referência de aproximadamente 4,3 ms no modelo 2.5G. O limiar de confiança local é 55%, com supressão de caixas duplicadas.

## Reconhecimento de pessoas

O app complementa a detecção com [ArcFace glintr100 ONNX](https://huggingface.co/HammadNaseer/arcface-glintr100-onnx). Na primeira execução, baixa o modelo (aprox. 261 MB), valida o SHA-256 e o mantém no armazenamento privado do app; é necessária conexão à internet apenas para esse download inicial. O cartão do modelo declara uso não comercial para pesquisa.

Para cadastrar alguém, informe o nome e toque em **Cadastrar rosto** enquanto apenas essa pessoa estiver visível. O app salva localmente um embedding facial por nome; cadastrar novamente o mesmo nome substitui o embedding anterior. O reconhecimento compara embeddings por similaridade de cosseno e mostra **Desconhecido** abaixo do limiar inicial de 0,45. Esse limiar é uma configuração inicial de protótipo, não uma garantia de identificação. **Apagar cadastros** remove os embeddings deste dispositivo. Imagens não são enviadas para o serviço do modelo.

Para verificar as dimensões aceitas, execute `dotnet run --project tests\FaceRecognitionCheck\FaceRecognitionCheck.csproj`. Para testar também a inferência e o cadastro com uma imagem sintética, acrescente `-- caminho\para\arcface-glintr100.onnx`; esse teste requer uma cópia local do modelo.