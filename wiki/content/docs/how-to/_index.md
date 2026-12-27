---
title: How-To Guides
weight: 2
sidebar:
  open: true
---

Each guide shows how to do one task. The guides assume that you have made a
first call with [Getting Started](Getting-Started.md). Most of them have
examples in Rust, Python and PowerShell. A guide that works in fewer
languages names them at its beginning.

## Choose and adjust a call

{{< cards >}}
  {{< card link="How-To-Choose-A-Function/" title="How To Choose A Function" subtitle="Find the function for your task in each language." >}}
  {{< card link="How-To-Write-A-Plan/" title="How To Write A Plan" subtitle="Choose the settings that describe a call." >}}
  {{< card link="How-To-Limit-Workers/" title="How To Limit Workers" subtitle="Use fewer processors, so that other programs keep some." >}}
  {{< card link="How-To-Handle-Errors/" title="How To Handle Errors" subtitle="Continue after a wrong argument, an unreadable file or a panic." >}}
{{< /cards >}}

## Make calls faster

{{< cards >}}
  {{< card link="How-To-Find-Out-Why-A-Call-Is-Slow/" title="How To Find Out Why A Call Is Slow" subtitle="Start here when a call is slower than you expect." >}}
  {{< card link="How-To-Pass-Arrays-Quickly/" title="How To Pass Arrays Quickly" subtitle="Avoid copies of your numbers in Python and PowerShell." >}}
  {{< card link="How-To-Handle-Uneven-Work/" title="How To Handle Uneven Work" subtitle="Keep all the workers busy when some items take much longer than others." >}}
  {{< card link="How-To-Calibrate-A-Computer/" title="How To Calibrate A Computer" subtitle="Measure how long it takes to start a parallel call, and save the result." >}}
  {{< card link="How-To-Check-What-A-Computer-Has/" title="How To Check What A Computer Has" subtitle="Find out how many processors there are, and whether there is a graphics card." >}}
{{< /cards >}}

## Work beside other work

{{< cards >}}
  {{< card link="How-To-Run-Work-In-The-Background/" title="How To Run Work In The Background" subtitle="Do something else during a call, lower the priority of a call, or stop it." >}}
  {{< card link="How-To-Read-Files-On-Separate-Threads/" title="How To Read Files On Separate Threads" subtitle="Keep the workers free while other threads wait for a disk or the network." >}}
  {{< card link="How-To-Send-Items-Between-Threads/" title="How To Send Items Between Threads" subtitle="Pass items from one thread of your program to another." >}}
  {{< card link="How-To-Run-Blocks-On-Your-Own-Threads/" title="How To Run Blocks On Your Own Threads" subtitle="Use the built-in operations on threads that your program already has." >}}
  {{< card link="How-To-Use-Worker-Processes/" title="How To Use Worker Processes" subtitle="Run code that can crash in a separate process." >}}
{{< /cards >}}

## Compare versions and results

{{< cards >}}
  {{< card link="How-To-Race-Several-Versions/" title="How To Race Several Versions" subtitle="Run several versions at the same time and keep one result." >}}
  {{< card link="How-To-Compare-Two-Results/" title="How To Compare Two Results" subtitle="Check that two calculations give exactly the same bytes." >}}
{{< /cards >}}

## Run code from another language

{{< cards >}}
  {{< card link="How-To-Run-WebAssembly-Functions/" title="How To Run WebAssembly Functions" subtitle="Run a function that is written in Rust, C or another language on all processors, from Python and PowerShell too." >}}
  {{< card link="How-To-Run-JAX-Functions/" title="How To Run JAX Functions" subtitle="Send arrays to a Python function that runs on a TPU, a graphics card or the processor." >}}
{{< /cards >}}

## Use a graphics card

{{< cards >}}
  {{< card link="How-To-Run-Work-On-A-GPU/" title="How To Run Work On A GPU" subtitle="Write a short program for a graphics card of any manufacturer, and run it." >}}
  {{< card link="How-To-Split-Work-Between-CPU-And-GPU/" title="How To Split Work Between CPU And GPU" subtitle="Use the faster of the two, or both at the same time." >}}
  {{< card link="How-To-Calculate-With-Matrices/" title="How To Calculate With Matrices" subtitle="Multiply many small matrices, solve equations and find eigenvalues." >}}
  {{< card link="How-To-Run-CUDA-Programs/" title="How To Run CUDA Programs" subtitle="Run a program that is written for NVIDIA graphics cards." >}}
  {{< card link="How-To-Run-Many-Small-Jobs-On-An-NVIDIA-GPU/" title="How To Run Many Small Jobs On An NVIDIA GPU" subtitle="Keep one program running on the card, and send it small jobs." >}}
  {{< card link="How-To-Write-A-Backend/" title="How To Write A Backend" subtitle="Connect Flynnel to a device that it does not know." >}}
{{< /cards >}}
