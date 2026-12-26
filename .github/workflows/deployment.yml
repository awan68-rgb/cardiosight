name: Catat deployment

on:
  push:
    branches: [main]

permissions:
  contents: read

jobs:
  deployment:
    runs-on: ubuntu-latest
    environment:
      name: production
      url: https://cardiosighttt.streamlit.app/
    steps:
      - run: echo "Aplikasi di-deploy oleh Streamlit Community Cloud"
