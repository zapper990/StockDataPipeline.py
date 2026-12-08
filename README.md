Requirements for Use:
1) Docked Desktop Installed
2) Hadoop
3) Python 3
4) Internet Connection
5) Spark-3.5.1
6) Alpaca API credentials for use (Make an account)

Requirements Part 2:
Create an .env and fill with:
"
ALPACA_API_KEY=

ALPACA_SECRET_KEY=
"

Then add YOUR SPECIFIC KEYS to the env at the appropriate lines.


To run any of these files, or make use of any of the bat files the user must:

1) Launch Docker Desktop (Windows)
2) Open PowerShell
3) Point to the Project Folder in PowerShell
4) Build the provided docker file. It will use the included "spark-3.5.1-bin-hadoop3.tgz"

A)
At this point the user can either double click on the Run_main.bat file to build stock data
onto local machine if it is not already there, and to update existent data to the current date.
