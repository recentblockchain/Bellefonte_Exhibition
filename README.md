# MindScape exhibition

The exhibition and its generated media are in `1210-Demo_Code/`. To view it
locally, run `python -m http.server 8000 --directory 1210-Demo_Code` and open
`http://localhost:8000` in a browser with video playback support.

[Open Mindspace_BF on GitHub Pages](https://recentblockchain.github.io/Bellefonte_Exhibition/1210-Demo_Code/).
Select **Open Exhibition with sound** to start the five-minute artworks with
their synchronized soundtracks.
[About the exhibition](https://recentblockchain.github.io/Bellefonte_Exhibition/1210-Demo_Code/about.html)
describes the artworks and the data-to-sound-to-image system.
[Methods and results](https://recentblockchain.github.io/Bellefonte_Exhibition/1210-Demo_Code/methods.html)
documents the synthetic data, equations, parameters, generated results,
limitations and references.

The synthetic daily dataset is distributed as a compressed `.csv.gz` file to
stay within GitHub's file size limit. The existing FastAPI template below is
unchanged and does not serve the exhibition.

# Deploy FastAPI on Render

Use this repo as a template to deploy a Python [FastAPI](https://fastapi.tiangolo.com) service on Render.

See https://render.com/docs/deploy-fastapi or follow the steps below:

## Manual Steps

1. You may use this repository directly or [create your own repository from this template](https://github.com/render-examples/fastapi/generate) if you'd like to customize the code.
2. Create a new Web Service on Render.
3. Specify the URL to your new repository or this repository.
4. Render will automatically detect that you are deploying a Python service and use `pip` to download the dependencies.
5. Specify the following as the Start Command.

    ```shell
    uvicorn main:app --host 0.0.0.0 --port $PORT
    ```

6. Click Create Web Service.

Or simply click:

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/render-examples/fastapi)

## Thanks

Thanks to [Harish](https://harishgarg.com) for the [inspiration to create a FastAPI quickstart for Render](https://twitter.com/harishkgarg/status/1435084018677010434) and for some sample code!